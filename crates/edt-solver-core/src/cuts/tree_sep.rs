//! Selective below-root cut pool reactivation with yield-based deterministic gating.

use crate::cuts::apply::compute_cut_score;
use crate::cuts::pool::select_fair_orthogonal_indices;
use crate::cuts::{Cut, CutId, CutScope, GlobalCutPool};
use crate::index::ColIdx;
use crate::lp::{Basis, LpProblem};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;

#[derive(Debug, Clone, Copy)]
pub struct CutRowObs {
    pub is_tight: bool,
    pub slack: f64,
    pub dual_abs: f64,
}

#[must_use]
pub fn observe_lp_cut_activity(
    lp: &LpProblem,
    orig_num_rows: usize,
    num_cuts: usize,
    basis: &Basis,
    primal: &[f64],
    row_duals: &[f64],
    degenerate_slack_tol: f64,
) -> Vec<CutRowObs> {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if num_cuts == 0 || basis.var_status.len() != n + m {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(num_cuts);
    for idx in 0..num_cuts {
        let r = orig_num_rows + idx;
        if r >= m {
            break;
        }
        let mut lhs = 0.0;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            lhs += lp.row_vals[pos] * primal.get(lp.row_cols[pos]).copied().unwrap_or(0.0);
        }
        let slack = lp.row_rhs[r] - lhs;
        let dual_abs = row_duals.get(r).copied().unwrap_or(0.0).abs();
        let is_basic = basis.var_status[n + r].is_basic();
        let is_tight = !is_basic || slack <= degenerate_slack_tol || dual_abs > 1e-9;
        out.push(CutRowObs {
            is_tight,
            slack,
            dual_abs,
        });
    }
    out
}

const TREE_POOL_WORK_FLOOR: u64 = 120_000;
const TREE_POOL_WORK_DIVISOR: u64 = 12;
const TREE_POOL_MAX_BACKOFF_NODES: u64 = 256;

#[derive(Debug, Clone)]
pub(crate) struct TreePoolSepState {
    tree_start_work: u64,
    pool_work_spent: u64,
    total_scans: u64,
    productive_scans: u64,
    consecutive_empty: u32,
    next_allowed_node: u64,
    cos_work: Vec<f64>,
}

impl TreePoolSepState {
    #[must_use]
    pub(crate) fn new(num_cols: usize, tree_start_work: u64) -> Self {
        Self {
            tree_start_work,
            pool_work_spent: 0,
            total_scans: 0,
            productive_scans: 0,
            consecutive_empty: 0,
            next_allowed_node: 0,
            cos_work: vec![0.0; num_cols],
        }
    }

    pub(crate) fn on_restart(&mut self, nodes_processed: u64) {
        self.consecutive_empty = 0;
        self.next_allowed_node = nodes_processed;
    }

    #[inline]
    #[must_use]
    pub(crate) const fn next_allowed_node(&self) -> u64 {
        self.next_allowed_node
    }

    #[must_use]
    fn work_cap(&self, cur_work: u64) -> u64 {
        let tree_work = cur_work.saturating_sub(self.tree_start_work);
        (tree_work / TREE_POOL_WORK_DIVISOR).max(TREE_POOL_WORK_FLOOR)
    }

    #[must_use]
    pub(crate) fn should_scan(
        &self,
        depth: u32,
        nodes_processed: u64,
        cur_work: u64,
        has_pooled: bool,
    ) -> bool {
        if !has_pooled || nodes_processed < self.next_allowed_node {
            return false;
        }
        if self.pool_work_spent >= self.work_cap(cur_work) {
            return false;
        }
        if depth <= 4 {
            return true;
        }
        let yield_rate = if self.total_scans >= 4 {
            (self.productive_scans as f64) / (self.total_scans as f64)
        } else {
            0.5
        };
        if depth <= 12 {
            yield_rate >= 0.25
        } else {
            yield_rate >= 0.50
        }
    }

    pub(crate) fn record_outcome(
        &mut self,
        depth: u32,
        nodes_processed: u64,
        work_delta: u64,
        productive: bool,
    ) {
        self.total_scans = self.total_scans.saturating_add(1);
        self.pool_work_spent = self.pool_work_spent.saturating_add(work_delta);
        if productive {
            self.productive_scans = self.productive_scans.saturating_add(1);
            self.consecutive_empty = 0;
            let cooldown = if depth <= 2 { 4 } else { 8 };
            self.next_allowed_node = nodes_processed.saturating_add(cooldown);
        } else {
            self.consecutive_empty = self.consecutive_empty.saturating_add(1);
            let shift = self.consecutive_empty.min(6);
            let skip = (4u64 << shift).min(TREE_POOL_MAX_BACKOFF_NODES);
            self.next_allowed_node = nodes_processed.saturating_add(skip);
        }
    }
}

pub(crate) struct TreePoolSelectCtx<'a> {
    pub(crate) orig_problem: &'a MipProblem,
    pub(crate) map: &'a PresolveMap,
    pub(crate) lp: &'a LpProblem,
    pub(crate) primal: &'a [f64],
    pub(crate) cur_inc_min_obj: Option<f64>,
    pub(crate) debug_sol: Option<&'a DebugSolution>,
    pub(crate) max_add: usize,
}

pub(crate) fn select_tree_pool_cuts(
    pool: &mut GlobalCutPool,
    sep_state: &mut TreePoolSepState,
    ctx: &TreePoolSelectCtx<'_>,
) -> Vec<(CutId, Cut)> {
    if ctx.max_add == 0 || !pool.has_pooled() {
        return Vec::new();
    }
    let policy = pool.policy();
    let max_cand = ctx.max_add.saturating_mul(2).max(16);
    let raw = pool.separate_with_min_efficacy(
        ctx.primal,
        ctx.cur_inc_min_obj,
        policy.tree_pool_min_efficacy,
        max_cand,
    );
    if raw.is_empty() {
        return Vec::new();
    }

    let obj_norm = ctx.lp.obj.iter().map(|v| v * v).sum::<f64>().sqrt();
    let max_cut_nnz = (ctx.lp.num_cols / 2).clamp(20, 400);
    let (ids, cuts): (Vec<CutId>, Vec<Cut>) = raw.into_iter().unzip();
    let scores: Vec<f64> = cuts
        .iter()
        .map(|c| compute_cut_score(c, &ctx.lp.obj, obj_norm, max_cut_nnz))
        .collect();
    if sep_state.cos_work.len() != ctx.lp.num_cols {
        sep_state.cos_work.resize(ctx.lp.num_cols, 0.0);
    }
    let (selected_idx, _) =
        select_fair_orthogonal_indices(&cuts, &scores, ctx.max_add, &mut sep_state.cos_work);

    let mut cut_slots: Vec<Option<Cut>> = cuts.into_iter().map(Some).collect();
    let mut chosen = Vec::with_capacity(selected_idx.len());
    for i in selected_idx {
        let Some(cut) = cut_slots[i].take() else {
            continue;
        };
        verify_tree_cut_paranoia(pool, ids[i], &cut, ctx);
        chosen.push((ids[i], cut));
    }
    chosen
}

fn verify_tree_cut_paranoia(
    pool: &GlobalCutPool,
    id: CutId,
    cut: &Cut,
    ctx: &TreePoolSelectCtx<'_>,
) {
    let Some(dbg) = ctx.debug_sol else {
        return;
    };
    let scope = pool.get(id).map_or(CutScope::Global, |e| e.scope);
    let should_check = match scope {
        CutScope::Global => true,
        CutScope::CutoffDependent { cutoff_min_obj } => {
            dbg.min_obj(ctx.orig_problem) < cutoff_min_obj - 1e-5
        }
        CutScope::Local(_) => false,
    };
    if !should_check {
        return;
    }
    let orig_cols: Vec<ColIdx> = cut
        .cols
        .iter()
        .map(|&c| ColIdx(ctx.map.reduced_to_orig[c] as u32))
        .collect();
    dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "tree_pool_reactivate");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::{CutPolicy, GlobalCut};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    fn tiny_mip() -> (MipProblem, PresolveMap, LpProblem) {
        let prob = MipProblem::new(
            "tree_sep_unit".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.5,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let map = PresolveMap {
            orig_num_vars: 2,
            reduced_to_orig: vec![0, 1],
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);
        (prob, map, lp)
    }

    #[test]
    fn retired_root_cut_reactivates_at_violated_child_vertex() {
        let (prob, map, lp) = tiny_mip();
        let mut pool = GlobalCutPool::new(0, CutPolicy::default());
        let cut = Cut {
            cols: vec![0, 1],
            vals: vec![1.0, 1.0],
            rhs: 1.0,
            efficacy: 0.3,
            norm: std::f64::consts::SQRT_2,
            family: "cmir",
        };
        let id = pool.insert_in_lp(GlobalCut::global(cut), 1, true);
        pool.retire_from_lp(id, true);

        let mut sep = TreePoolSepState::new(2, 0);
        let child_primal = [0.7, 0.8];
        let ctx = TreePoolSelectCtx {
            orig_problem: &prob,
            map: &map,
            lp: &lp,
            primal: &child_primal,
            cur_inc_min_obj: None,
            debug_sol: None,
            max_add: 8,
        };
        let chosen = select_tree_pool_cuts(&mut pool, &mut sep, &ctx);
        assert_eq!(chosen.len(), 1);
        assert_eq!(chosen[0].0, id);
        assert!(chosen[0].1.efficacy > 0.3);
    }

    #[test]
    fn zero_yield_backoff_halts_scanning_deterministically() {
        let mut sep = TreePoolSepState::new(4, 0);
        assert!(sep.should_scan(1, 0, 0, true));
        sep.record_outcome(1, 1, 100, false);
        assert!(!sep.should_scan(1, 5, 1000, true));
        assert!(sep.should_scan(1, 9, 1000, true));

        for step in 0..6u64 {
            let n = sep.next_allowed_node + step;
            sep.record_outcome(1, n, 100, false);
        }
        assert!(!sep.should_scan(8, sep.next_allowed_node + 1, 1_000_000, true));
        assert!(!sep.should_scan(15, sep.next_allowed_node + 1, 1_000_000, true));
        assert!(!sep.should_scan(1, sep.next_allowed_node - 1, 1_000_000, true));
    }

    #[test]
    fn paranoia_check_validates_selected_tree_pool_cut() {
        let (prob, map, lp) = tiny_mip();
        let mut pool = GlobalCutPool::new(0, CutPolicy::default());
        let cut = Cut {
            cols: vec![0, 1],
            vals: vec![1.0, 1.0],
            rhs: 1.0,
            efficacy: 0.3,
            norm: std::f64::consts::SQRT_2,
            family: "cmir",
        };
        let id = pool.insert(GlobalCut::global(cut));
        let dbg = DebugSolution::new(vec![0.0, 1.0], 1e-6);
        let mut sep = TreePoolSepState::new(2, 0);
        let child_primal = [0.6, 0.8];
        let ctx = TreePoolSelectCtx {
            orig_problem: &prob,
            map: &map,
            lp: &lp,
            primal: &child_primal,
            cur_inc_min_obj: None,
            debug_sol: Some(&dbg),
            max_add: 4,
        };
        let chosen = select_tree_pool_cuts(&mut pool, &mut sep, &ctx);
        assert_eq!(chosen.len(), 1);
        assert_eq!(chosen[0].0, id);
    }
}
