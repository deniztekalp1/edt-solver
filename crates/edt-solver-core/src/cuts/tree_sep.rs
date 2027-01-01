//! Selective below-root cut pool reactivation and globally certified fresh separation.

use crate::budget::Timer;
use crate::cuts::clique::separate_clique_cuts;
use crate::cuts::cmir::separate_cmir_cuts;
use crate::cuts::cover::separate_knapsack_cover_cuts;
use crate::cuts::flow_cover::separate_flow_cover_cuts;
use crate::cuts::gmi::{GlobalGmiGuard, separate_gmi_cuts_global_certified};
use crate::cuts::implied_bound::separate_implied_bound_cuts;
use crate::cuts::manage::clique_cap_reached;
use crate::cuts::manage::compute_cut_score;
use crate::cuts::mcf::separate_mcf_cuts;
use crate::cuts::pool::{CutContext, is_orthogonal, select_fair_orthogonal_indices};
use crate::cuts::zero_half::separate_zero_half_cuts;
use crate::cuts::{Cut, CutId, CutScope, GlobalCut, GlobalCutPool, RootCutCache};
use crate::index::{ColIdx, NodeId};
use crate::lp::{Basis, LpProblem};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::stats::SubsystemTelemetry;
use crate::toggles::{Component, SolverToggles};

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

#[derive(Debug, Clone, Copy)]
struct SepBudgetPolicy {
    work_floor: u64,
    work_divisor: u64,
    base_cooldown_shallow: u64,
    base_cooldown_deep: u64,
    backoff_base: u64,
    backoff_max_shift: u32,
    max_backoff_nodes: u64,
}

const POOL_SEP_POLICY: SepBudgetPolicy = SepBudgetPolicy {
    work_floor: TREE_POOL_WORK_FLOOR,
    work_divisor: TREE_POOL_WORK_DIVISOR,
    base_cooldown_shallow: 4,
    base_cooldown_deep: 8,
    backoff_base: 4,
    backoff_max_shift: 6,
    max_backoff_nodes: TREE_POOL_MAX_BACKOFF_NODES,
};

const FRESH_SEP_POLICY: SepBudgetPolicy = SepBudgetPolicy {
    work_floor: TREE_FRESH_WORK_FLOOR,
    work_divisor: TREE_FRESH_WORK_DIVISOR,
    base_cooldown_shallow: 32,
    base_cooldown_deep: 64,
    backoff_base: 32,
    backoff_max_shift: 4,
    max_backoff_nodes: TREE_FRESH_MAX_BACKOFF_NODES,
};

#[derive(Debug, Clone)]
struct SepBackoffBudget {
    tree_start_work: u64,
    work_spent: u64,
    total_scans: u64,
    productive_scans: u64,
    consecutive_empty: u32,
    next_allowed_node: u64,
    policy: SepBudgetPolicy,
}

impl SepBackoffBudget {
    const fn new(tree_start_work: u64, policy: SepBudgetPolicy) -> Self {
        Self {
            tree_start_work,
            work_spent: 0,
            total_scans: 0,
            productive_scans: 0,
            consecutive_empty: 0,
            next_allowed_node: 0,
            policy,
        }
    }

    fn on_restart(&mut self, nodes_processed: u64) {
        self.consecutive_empty = 0;
        self.next_allowed_node = nodes_processed;
    }

    fn work_cap(&self, cur_work: u64) -> u64 {
        let tree_work = cur_work.saturating_sub(self.tree_start_work);
        (tree_work / self.policy.work_divisor).max(self.policy.work_floor)
    }

    fn has_round_budget(&self, nodes_processed: u64, cur_work: u64) -> bool {
        nodes_processed >= self.next_allowed_node && self.work_spent < self.work_cap(cur_work)
    }

    fn yield_rate(&self, default_early: f64) -> f64 {
        if self.total_scans >= 4 {
            (self.productive_scans as f64) / (self.total_scans as f64)
        } else {
            default_early
        }
    }

    fn record_outcome(&mut self, depth: u32, nodes_processed: u64, work_delta: u64, prod: bool) {
        self.total_scans = self.total_scans.saturating_add(1);
        self.work_spent = self.work_spent.saturating_add(work_delta);
        if prod {
            self.productive_scans = self.productive_scans.saturating_add(1);
            self.consecutive_empty = 0;
            let cooldown = if depth <= 2 {
                self.policy.base_cooldown_shallow
            } else {
                self.policy.base_cooldown_deep
            };
            self.next_allowed_node = nodes_processed.saturating_add(cooldown);
        } else {
            self.consecutive_empty = self.consecutive_empty.saturating_add(1);
            let shift = self.consecutive_empty.min(self.policy.backoff_max_shift);
            let skip = (self.policy.backoff_base << shift).min(self.policy.max_backoff_nodes);
            self.next_allowed_node = nodes_processed.saturating_add(skip);
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TreePoolSepState {
    budget: SepBackoffBudget,
    cos_work: Vec<f64>,
}

impl TreePoolSepState {
    #[must_use]
    pub(crate) fn new(num_cols: usize, tree_start_work: u64) -> Self {
        Self {
            budget: SepBackoffBudget::new(tree_start_work, POOL_SEP_POLICY),
            cos_work: vec![0.0; num_cols],
        }
    }

    pub(crate) fn on_restart(&mut self, nodes_processed: u64) {
        self.budget.on_restart(nodes_processed);
    }

    #[must_use]
    pub(crate) fn has_round_budget(&self, nodes_processed: u64, cur_work: u64) -> bool {
        self.budget.has_round_budget(nodes_processed, cur_work)
    }

    #[must_use]
    pub(crate) fn should_scan(
        &self,
        depth: u32,
        nodes_processed: u64,
        cur_work: u64,
        has_pooled: bool,
    ) -> bool {
        if !has_pooled || !self.budget.has_round_budget(nodes_processed, cur_work) {
            return false;
        }
        if depth <= 4 {
            return true;
        }
        let yield_rate = self.budget.yield_rate(0.5);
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
        self.budget
            .record_outcome(depth, nodes_processed, work_delta, productive);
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
    if chosen.is_empty() {
        pool.clear_selected_pins();
    }
    chosen
}

fn verify_scoped_cut_paranoia(
    orig_problem: &MipProblem,
    map: &PresolveMap,
    debug_sol: Option<&DebugSolution>,
    scope: CutScope,
    cut: &Cut,
    label: &str,
) {
    let Some(dbg) = debug_sol else {
        return;
    };
    let should_check = match scope {
        CutScope::Global => true,
        CutScope::CutoffDependent { cutoff_min_obj } => {
            dbg.min_obj(orig_problem) < cutoff_min_obj - 1e-5
        }
        CutScope::Local(_) => false,
    };
    if !should_check {
        return;
    }
    let orig_cols: Vec<ColIdx> = cut
        .cols
        .iter()
        .map(|&c| ColIdx(map.reduced_to_orig[c] as u32))
        .collect();
    dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
}

fn verify_tree_cut_paranoia(
    pool: &GlobalCutPool,
    id: CutId,
    cut: &Cut,
    ctx: &TreePoolSelectCtx<'_>,
) {
    let scope = pool.get(id).map_or(CutScope::Global, |e| e.scope);
    verify_scoped_cut_paranoia(
        ctx.orig_problem,
        ctx.map,
        ctx.debug_sol,
        scope,
        cut,
        "tree_pool_reactivate",
    );
}

const TREE_FRESH_WORK_FLOOR: u64 = 40_000;
const TREE_FRESH_WORK_DIVISOR: u64 = 25;
const TREE_FRESH_MAX_BACKOFF_NODES: u64 = 512;
const TREE_FRESH_GMI_MAX_ROWS: usize = 12;
const TREE_FRESH_HEAVY_ROW_LIMIT: usize = 2_000;

#[derive(Debug, Clone)]
pub(crate) struct TreeFreshSepState {
    budget: SepBackoffBudget,
}

impl TreeFreshSepState {
    #[must_use]
    pub(crate) const fn new(tree_start_work: u64) -> Self {
        Self {
            budget: SepBackoffBudget::new(tree_start_work, FRESH_SEP_POLICY),
        }
    }

    pub(crate) fn on_restart(&mut self, nodes_processed: u64) {
        self.budget.on_restart(nodes_processed);
    }

    #[must_use]
    pub(crate) fn has_round_budget(&self, nodes_processed: u64, cur_work: u64) -> bool {
        self.budget.has_round_budget(nodes_processed, cur_work)
    }

    #[must_use]
    pub(crate) fn should_separate(
        &self,
        depth: u32,
        max_depth: u32,
        nodes_processed: u64,
        cur_work: u64,
    ) -> bool {
        if depth == 0
            || depth > max_depth
            || !self.budget.has_round_budget(nodes_processed, cur_work)
        {
            return false;
        }
        depth <= 2 || self.budget.yield_rate(1.0) >= 0.25
    }

    pub(crate) fn record_outcome(
        &mut self,
        depth: u32,
        nodes_processed: u64,
        work_delta: u64,
        productive: bool,
    ) {
        self.budget
            .record_outcome(depth, nodes_processed, work_delta, productive);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TreeFreshGmiInput<'a> {
    pub(crate) basis: &'a Basis,
    pub(crate) node_lb: &'a [f64],
    pub(crate) node_ub: &'a [f64],
}

pub(crate) struct TreeFreshSepCtx<'a> {
    pub(crate) orig_problem: &'a MipProblem,
    pub(crate) reduced: &'a MipProblem,
    pub(crate) map: &'a PresolveMap,
    pub(crate) lp: &'a LpProblem,
    pub(crate) orig_num_rows: usize,
    pub(crate) active_cuts: &'a [CutId],
    pub(crate) primal: &'a [f64],
    pub(crate) gmi: Option<TreeFreshGmiInput<'a>>,
    pub(crate) preselected: &'a [Cut],
    pub(crate) lp_bounds_scope: CutScope,
    pub(crate) cur_inc_min_obj: Option<f64>,
    pub(crate) toggles: &'a SolverToggles,
    pub(crate) debug_sol: Option<&'a DebugSolution>,
    pub(crate) max_add: usize,
}

#[derive(Default)]
pub(crate) struct TreeFreshSepResult {
    pub(crate) selected: Vec<GlobalCut>,
    pub(crate) unselected: Vec<GlobalCut>,
}

fn collect_structural_family(
    family: &'static str,
    scope: CutScope,
    min_efficacy: f64,
    telemetry: &mut SubsystemTelemetry,
    out: &mut Vec<GlobalCut>,
    run: impl FnOnce(&mut Vec<Cut>),
) {
    let t = Timer::start();
    let mut raw = Vec::new();
    run(&mut raw);
    let elapsed_s = t.elapsed_s();
    let mut kept = 0u64;
    for mut cut in raw {
        cut.family = family;
        if cut.efficacy < min_efficacy {
            continue;
        }
        if let Some(gc) = GlobalCut::try_certify(cut, scope) {
            out.push(gc);
            kept += 1;
        }
    }
    if kept > 0 || elapsed_s > 0.0 {
        telemetry.record_cut_generated(family, kept, elapsed_s);
    }
}

fn collect_tree_fresh_gmi(
    cut_ctx: &CutContext<'_>,
    ctx: &TreeFreshSepCtx<'_>,
    row_scopes: &[CutScope],
    min_eff: f64,
    telemetry: &mut SubsystemTelemetry,
    out: &mut Vec<GlobalCut>,
) {
    let Some(gmi_in) = ctx.gmi else {
        return;
    };
    let t = Timer::start();
    let guard = GlobalGmiGuard {
        global_lb: &ctx.lp.col_lb,
        global_ub: &ctx.lp.col_ub,
        node_lb: gmi_in.node_lb,
        node_ub: gmi_in.node_ub,
        row_scopes,
        base_scope: ctx.lp_bounds_scope,
        cur_inc_min_obj: ctx.cur_inc_min_obj,
        max_frac_rows: TREE_FRESH_GMI_MAX_ROWS,
    };
    let mut gmi_out = Vec::new();
    separate_gmi_cuts_global_certified(cut_ctx, gmi_in.basis, &guard, &mut gmi_out);
    let elapsed_s = t.elapsed_s();
    let mut kept = 0u64;
    for gc in gmi_out {
        if gc.cut().efficacy >= min_eff {
            out.push(gc);
            kept += 1;
        }
    }
    if kept > 0 || elapsed_s > 0.0 {
        telemetry.record_cut_generated(Component::Gmi.as_str(), kept, elapsed_s);
    }
}

fn collect_tree_fresh_candidates(
    pre: &crate::cuts::pool::RootCutPrecomp,
    ctx: &TreeFreshSepCtx<'_>,
    row_scopes: &[CutScope],
    min_eff: f64,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<GlobalCut> {
    let cut_ctx = CutContext {
        lp: ctx.lp,
        primal: ctx.primal,
        is_int: &pre.is_int,
        is_bin: &pre.is_bin,
        row_is_int_slack: &pre.row_is_int_slack,
        vubs: &pre.vubs,
        vlbs: &pre.vlbs,
        orig_num_rows: ctx.orig_num_rows,
        max_cut_nnz: pre.max_cut_nnz,
    };
    let mut certified: Vec<GlobalCut> = Vec::new();
    let active_cuts = ctx.lp.num_rows.saturating_sub(ctx.orig_num_rows);
    let scope = ctx.lp_bounds_scope;
    let run_heavy = ctx.orig_num_rows <= TREE_FRESH_HEAVY_ROW_LIMIT;
    if run_heavy && ctx.toggles.is_enabled(Component::Cmir) {
        collect_structural_family(
            Component::Cmir.as_str(),
            scope,
            min_eff,
            telemetry,
            &mut certified,
            |buf| separate_cmir_cuts(&cut_ctx, buf),
        );
    }
    if run_heavy && ctx.toggles.is_enabled(Component::FlowCover) {
        collect_structural_family(
            Component::FlowCover.as_str(),
            scope,
            min_eff,
            telemetry,
            &mut certified,
            |buf| separate_flow_cover_cuts(&cut_ctx, buf),
        );
    }
    if run_heavy && ctx.toggles.is_enabled(Component::KnapsackCover) {
        collect_structural_family(
            Component::KnapsackCover.as_str(),
            scope,
            min_eff,
            telemetry,
            &mut certified,
            |buf| separate_knapsack_cover_cuts(&cut_ctx, buf),
        );
    }
    if ctx.toggles.is_enabled(Component::CliqueCuts)
        && !clique_cap_reached(ctx.orig_num_rows, active_cuts)
    {
        collect_structural_family("clique", scope, min_eff, telemetry, &mut certified, |buf| {
            separate_clique_cuts(&cut_ctx, &pre.clique_graph, buf);
        });
    }
    if ctx.toggles.is_enabled(Component::ImpliedBoundCuts) {
        collect_structural_family(
            "implied_bound",
            scope,
            min_eff,
            telemetry,
            &mut certified,
            |buf| separate_implied_bound_cuts(&cut_ctx, &pre.implied_bounds, buf),
        );
    }
    if run_heavy && ctx.toggles.is_enabled(Component::ZeroHalf) {
        collect_structural_family(
            Component::ZeroHalf.as_str(),
            scope,
            min_eff,
            telemetry,
            &mut certified,
            |buf| separate_zero_half_cuts(&cut_ctx, buf),
        );
    }
    if ctx.toggles.is_enabled(Component::McfCuts) && !pre.mcf_graph.is_empty() {
        collect_structural_family(
            Component::McfCuts.as_str(),
            scope,
            min_eff,
            telemetry,
            &mut certified,
            |buf| separate_mcf_cuts(&cut_ctx, &pre.mcf_graph, buf),
        );
    }
    if ctx.toggles.is_enabled(Component::Gmi) {
        collect_tree_fresh_gmi(
            &cut_ctx,
            ctx,
            row_scopes,
            min_eff,
            telemetry,
            &mut certified,
        );
    }
    certified
}

pub(crate) fn separate_tree_fresh_cuts(
    cache: &mut RootCutCache,
    ctx: &TreeFreshSepCtx<'_>,
    telemetry: &mut SubsystemTelemetry,
) -> TreeFreshSepResult {
    if ctx.max_add == 0
        || !ctx.lp_bounds_scope.is_global_repository_eligible()
        || !ctx.lp_bounds_scope.is_valid_for_cutoff(ctx.cur_inc_min_obj)
    {
        return TreeFreshSepResult::default();
    }

    let min_eff = cache.pool.policy().tree_fresh_min_efficacy;
    let row_scopes: Vec<CutScope> = (0..ctx.lp.num_rows)
        .map(|r| {
            if r < ctx.orig_num_rows {
                ctx.lp_bounds_scope
            } else {
                ctx.active_cuts
                    .get(r - ctx.orig_num_rows)
                    .and_then(|&id| cache.pool.get(id))
                    .map_or(CutScope::Local(NodeId(0)), |e| e.scope)
            }
        })
        .collect();

    let Some(pre) = cache.ensure_precomp(ctx.reduced, ctx.lp, ctx.orig_num_rows, ctx.toggles)
    else {
        return TreeFreshSepResult::default();
    };
    if pre.cos_work.len() != ctx.lp.num_cols {
        pre.cos_work.resize(ctx.lp.num_cols, 0.0);
    }
    let mut certified = collect_tree_fresh_candidates(pre, ctx, &row_scopes, min_eff, telemetry);
    if !ctx.preselected.is_empty() {
        certified.retain(|gc| is_orthogonal(gc.cut(), ctx.preselected, &mut pre.cos_work));
    }
    if certified.is_empty() {
        return TreeFreshSepResult::default();
    }

    for gc in &certified {
        verify_scoped_cut_paranoia(
            ctx.orig_problem,
            ctx.map,
            ctx.debug_sol,
            gc.scope(),
            gc.cut(),
            "tree_fresh_cut",
        );
    }

    let raw_cuts: Vec<Cut> = certified.iter().map(|gc| gc.cut().clone()).collect();
    let scores: Vec<f64> = raw_cuts
        .iter()
        .map(|c| compute_cut_score(c, &ctx.lp.obj, pre.obj_norm, pre.max_cut_nnz))
        .collect();
    let (selected_idx, _) =
        select_fair_orthogonal_indices(&raw_cuts, &scores, ctx.max_add, &mut pre.cos_work);

    let mut slots: Vec<Option<GlobalCut>> = certified.into_iter().map(Some).collect();
    let mut selected = Vec::with_capacity(selected_idx.len());
    for i in selected_idx {
        if let Some(gc) = slots[i].take() {
            selected.push(gc);
        }
    }
    let max_unselected = ctx.max_add.saturating_mul(2);
    let mut remaining: Vec<usize> = (0..slots.len()).filter(|&i| slots[i].is_some()).collect();
    remaining.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let unselected: Vec<GlobalCut> = remaining
        .into_iter()
        .take(max_unselected)
        .filter_map(|i| slots[i].take())
        .collect();
    TreeFreshSepResult {
        selected,
        unselected,
    }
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
            let n = sep.budget.next_allowed_node + step;
            sep.record_outcome(1, n, 100, false);
        }
        assert!(!sep.should_scan(8, sep.budget.next_allowed_node + 1, 1_000_000, true));
        assert!(!sep.should_scan(15, sep.budget.next_allowed_node + 1, 1_000_000, true));
        assert!(!sep.should_scan(1, sep.budget.next_allowed_node - 1, 1_000_000, true));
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

    type TestRowSpec = (RowSense, f64, f64, Vec<(usize, f64)>);

    fn make_mip_from_rows(
        name: &str,
        var_specs: &[(VarType, f64, f64, f64)],
        row_specs: &[TestRowSpec],
    ) -> MipProblem {
        let vars = var_specs
            .iter()
            .enumerate()
            .map(|(i, &(vt, lb, ub, obj))| Variable {
                name: format!("x{i}"),
                var_type: vt,
                lb,
                ub,
                obj,
            })
            .collect();
        let rows = row_specs
            .iter()
            .enumerate()
            .map(|(r, (sense, lhs, rhs, terms))| ConstraintRow {
                name: format!("r{r}"),
                sense: *sense,
                lhs: *lhs,
                rhs: *rhs,
                cols: terms.iter().map(|&(c, _)| ColIdx(c as u32)).collect(),
                vals: terms.iter().map(|&(_, v)| v).collect(),
            })
            .collect();
        MipProblem::new(
            name.to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn build_small_mips_part1() -> Vec<MipProblem> {
        let b = |obj| (VarType::Binary, 0.0, 1.0, obj);
        let gi = |lb, ub, obj| (VarType::Integer, lb, ub, obj);
        let le = |rhs, terms: Vec<(usize, f64)>| (RowSense::Le, f64::NEG_INFINITY, rhs, terms);
        let bs = |objs: &[f64]| objs.iter().map(|&o| b(o)).collect::<Vec<_>>();

        vec![
            make_mip_from_rows(
                "bin_multiknap",
                &bs(&[-7.0, -6.0, -5.0, -8.0, -4.0, -9.0, -3.0]),
                &[
                    le(
                        11.0,
                        vec![
                            (0, 4.0),
                            (1, 3.0),
                            (2, 2.0),
                            (3, 5.0),
                            (4, 2.0),
                            (5, 6.0),
                            (6, 1.0),
                        ],
                    ),
                    le(
                        8.0,
                        vec![
                            (0, 2.0),
                            (1, 4.0),
                            (2, 3.0),
                            (3, 2.0),
                            (4, 3.0),
                            (5, 3.0),
                            (6, 2.0),
                        ],
                    ),
                    le(
                        3.0,
                        vec![
                            (0, 1.0),
                            (1, 1.0),
                            (2, 1.0),
                            (3, 1.0),
                            (4, 1.0),
                            (5, 1.0),
                            (6, 1.0),
                        ],
                    ),
                ],
            ),
            // 2. Binary set packing / clique + cover
            make_mip_from_rows(
                "bin_clique_cover",
                &[
                    b(-5.0),
                    b(-4.0),
                    b(-6.0),
                    b(-5.0),
                    b(-7.0),
                    b(-3.0),
                    b(-4.0),
                    b(-6.0),
                ],
                &[
                    le(1.0, vec![(0, 1.0), (1, 1.0)]),
                    le(1.0, vec![(1, 1.0), (2, 1.0)]),
                    le(1.0, vec![(0, 1.0), (2, 1.0)]),
                    le(1.0, vec![(3, 1.0), (4, 1.0)]),
                    le(1.0, vec![(4, 1.0), (5, 1.0)]),
                    le(1.0, vec![(3, 1.0), (5, 1.0)]),
                    le(7.0, vec![(0, 3.0), (2, 4.0), (4, 3.0), (6, 4.0), (7, 5.0)]),
                ],
            ),
            // 3. Binary odd-cycle / zero-half parity
            make_mip_from_rows(
                "bin_zero_half",
                &[b(-3.0), b(-4.0), b(-5.0), b(-2.0), b(-6.0), b(-3.0)],
                &[
                    le(3.0, vec![(0, 2.0), (1, 2.0), (2, 1.0)]),
                    le(3.0, vec![(1, 2.0), (2, 2.0), (3, 1.0)]),
                    le(3.0, vec![(2, 2.0), (3, 2.0), (4, 1.0)]),
                    le(3.0, vec![(3, 2.0), (4, 2.0), (5, 1.0)]),
                    le(3.0, vec![(4, 2.0), (5, 2.0), (0, 1.0)]),
                ],
            ),
            // 4. General integer multi-knapsack [0, 3]
            make_mip_from_rows(
                "gen_int_knap",
                &[
                    gi(0.0, 3.0, -5.0),
                    gi(0.0, 3.0, -7.0),
                    gi(0.0, 3.0, -4.0),
                    gi(0.0, 3.0, -6.0),
                ],
                &[
                    le(13.0, vec![(0, 3.0), (1, 5.0), (2, 2.0), (3, 4.0)]),
                    le(11.0, vec![(0, 4.0), (1, 2.0), (2, 3.0), (3, 3.0)]),
                    le(7.0, vec![(0, 2.0), (1, 2.0), (2, 1.0), (3, 2.0)]),
                ],
            ),
        ]
    }

    fn build_small_mips_part2() -> Vec<MipProblem> {
        let b = |obj| (VarType::Binary, 0.0, 1.0, obj);
        let gi = |lb, ub, obj| (VarType::Integer, lb, ub, obj);
        let ct = |lb, ub, obj| (VarType::Continuous, lb, ub, obj);
        let le = |rhs, terms: Vec<(usize, f64)>| (RowSense::Le, f64::NEG_INFINITY, rhs, terms);
        let eq = |rhs, terms: Vec<(usize, f64)>| (RowSense::Eq, rhs, rhs, terms);

        vec![
            // 5. General integer with negative lower bounds [-2, 2]
            make_mip_from_rows(
                "gen_int_neg_bounds",
                &[
                    gi(-2.0, 2.0, -4.0),
                    gi(-2.0, 2.0, -5.0),
                    gi(-2.0, 2.0, -3.0),
                    gi(-2.0, 2.0, -6.0),
                ],
                &[
                    le(3.0, vec![(0, 2.0), (1, 3.0), (2, 1.0), (3, 2.0)]),
                    le(2.0, vec![(0, 3.0), (1, -1.0), (2, 2.0), (3, 3.0)]),
                    le(4.0, vec![(0, -1.0), (1, 2.0), (2, 3.0), (3, 2.0)]),
                ],
            ),
            // 6. Mixed binary + continuous VUB / flow-cover fixed-charge
            make_mip_from_rows(
                "mixed_flow_cover",
                &[
                    b(4.0),
                    b(5.0),
                    b(3.0),
                    b(6.0),
                    ct(0.0, 5.0, -2.0),
                    ct(0.0, 4.0, -2.5),
                    ct(0.0, 6.0, -1.5),
                    ct(0.0, 3.0, -3.0),
                ],
                &[
                    le(0.0, vec![(4, 1.0), (0, -5.0)]),
                    le(0.0, vec![(5, 1.0), (1, -4.0)]),
                    le(0.0, vec![(6, 1.0), (2, -6.0)]),
                    le(0.0, vec![(7, 1.0), (3, -3.0)]),
                    le(9.5, vec![(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]),
                    le(-5.5, vec![(4, -1.0), (5, -1.0), (6, -1.0), (7, -1.0)]),
                ],
            ),
            // 7. Mixed general integer [0, 3] + continuous [0, 5]
            make_mip_from_rows(
                "mixed_gen_int_cont",
                &[
                    gi(0.0, 3.0, -5.0),
                    gi(0.0, 3.0, -4.0),
                    gi(0.0, 3.0, -6.0),
                    ct(0.0, 5.0, -2.0),
                    ct(0.0, 5.0, -1.5),
                ],
                &[
                    le(10.5, vec![(0, 3.0), (1, 2.0), (2, 4.0), (3, 1.0)]),
                    le(8.5, vec![(0, 1.0), (1, 3.0), (2, 2.0), (4, 1.5)]),
                    le(2.0, vec![(3, 1.0), (0, -2.0)]),
                    le(1.0, vec![(4, 1.0), (1, -1.5)]),
                ],
            ),
            // 8. Equality + inequality mixed binary
            make_mip_from_rows(
                "bin_eq_and_le",
                &[
                    b(-6.0),
                    b(-5.0),
                    b(-7.0),
                    b(-4.0),
                    b(-8.0),
                    b(-3.0),
                    b(-5.0),
                ],
                &[
                    eq(
                        3.0,
                        vec![
                            (0, 1.0),
                            (1, 1.0),
                            (2, 1.0),
                            (3, 1.0),
                            (4, 1.0),
                            (5, 1.0),
                            (6, 1.0),
                        ],
                    ),
                    le(
                        9.0,
                        vec![
                            (0, 4.0),
                            (1, 2.0),
                            (2, 5.0),
                            (3, 1.0),
                            (4, 6.0),
                            (5, 2.0),
                            (6, 3.0),
                        ],
                    ),
                    le(5.0, vec![(0, 2.0), (1, 3.0), (2, 1.0), (4, 3.0), (6, 2.0)]),
                ],
            ),
        ]
    }

    fn build_small_mips_part3() -> Vec<MipProblem> {
        let b = |obj| (VarType::Binary, 0.0, 1.0, obj);
        let gi = |lb, ub, obj| (VarType::Integer, lb, ub, obj);
        let ct = |lb, ub, obj| (VarType::Continuous, lb, ub, obj);
        let le = |rhs, terms: Vec<(usize, f64)>| (RowSense::Le, f64::NEG_INFINITY, rhs, terms);
        let rng = |lhs, rhs, terms: Vec<(usize, f64)>| (RowSense::Le, lhs, rhs, terms);

        vec![
            // 9. Ranged constraint mixed-integer
            make_mip_from_rows(
                "ranged_mip",
                &[
                    gi(0.0, 2.0, -4.0),
                    gi(0.0, 2.0, -5.0),
                    gi(0.0, 2.0, -3.0),
                    ct(0.0, 4.0, -1.0),
                ],
                &[
                    rng(3.5, 8.5, vec![(0, 2.0), (1, 3.0), (2, 2.0), (3, 1.0)]),
                    le(5.5, vec![(0, 3.0), (1, 1.0), (2, 2.0)]),
                    le(0.0, vec![(3, 1.0), (0, -2.0), (2, -1.0)]),
                ],
            ),
            // 10. Negative-coefficient general integer
            make_mip_from_rows(
                "neg_coeff_int",
                &[
                    gi(0.0, 3.0, -6.0),
                    gi(0.0, 3.0, -5.0),
                    gi(0.0, 3.0, -4.0),
                    gi(0.0, 3.0, -3.0),
                ],
                &[
                    le(4.0, vec![(0, 3.0), (1, -2.0), (2, 2.0), (3, 1.0)]),
                    le(5.0, vec![(0, -1.0), (1, 3.0), (2, 2.0), (3, 2.0)]),
                    le(7.0, vec![(0, 2.0), (1, 2.0), (2, -1.0), (3, 3.0)]),
                ],
            ),
            // 11. Coupled lot-sizing binary + continuous
            make_mip_from_rows(
                "lot_size_mip",
                &[
                    b(7.0),
                    b(6.0),
                    b(8.0),
                    b(5.0),
                    ct(0.0, 6.0, 1.0),
                    ct(0.0, 6.0, 1.2),
                    ct(0.0, 6.0, 0.9),
                    ct(0.0, 6.0, 1.1),
                ],
                &[
                    le(0.0, vec![(4, 1.0), (0, -5.0)]),
                    le(0.0, vec![(5, 1.0), (1, -5.0)]),
                    le(0.0, vec![(6, 1.0), (2, -5.0)]),
                    le(0.0, vec![(7, 1.0), (3, -5.0)]),
                    le(-2.5, vec![(4, -1.0)]),
                    le(-6.5, vec![(4, -1.0), (5, -1.0)]),
                    le(-10.5, vec![(4, -1.0), (5, -1.0), (6, -1.0)]),
                    le(-13.5, vec![(4, -1.0), (5, -1.0), (6, -1.0), (7, -1.0)]),
                ],
            ),
            // 12. Prime-weight dense integer knapsack (strong GMI at depths 1..4)
            make_mip_from_rows(
                "prime_knap",
                &[
                    gi(0.0, 2.0, -11.0),
                    gi(0.0, 2.0, -13.0),
                    gi(0.0, 2.0, -17.0),
                    gi(0.0, 2.0, -19.0),
                    gi(0.0, 2.0, -7.0),
                ],
                &[
                    le(
                        19.0,
                        vec![(0, 5.0), (1, 7.0), (2, 11.0), (3, 13.0), (4, 3.0)],
                    ),
                    le(14.0, vec![(0, 7.0), (1, 3.0), (2, 5.0), (3, 7.0), (4, 5.0)]),
                ],
            ),
        ]
    }

    fn build_12_exhaustive_small_mips() -> Vec<MipProblem> {
        let mut out = build_small_mips_part1();
        out.extend(build_small_mips_part2());
        out.extend(build_small_mips_part3());
        out
    }

    fn enumerate_int_assignments_rec(
        idx: usize,
        int_cols: &[(usize, i64, i64)],
        cur: &mut [f64],
        out: &mut Vec<Vec<f64>>,
    ) {
        if idx == int_cols.len() {
            out.push(cur.to_vec());
            return;
        }
        let (col, lo, hi) = int_cols[idx];
        for val in lo..=hi {
            cur[col] = val as f64;
            enumerate_int_assignments_rec(idx + 1, int_cols, cur, out);
        }
    }

    fn enumerate_int_assignments(prob: &MipProblem) -> Vec<Vec<f64>> {
        let int_cols: Vec<(usize, i64, i64)> = prob
            .vars
            .iter()
            .enumerate()
            .filter(|(_, v)| matches!(v.var_type, VarType::Binary | VarType::Integer))
            .map(|(j, v)| (j, v.lb.ceil() as i64, v.ub.floor() as i64))
            .collect();
        let mut results = Vec::new();
        let mut cur = vec![0.0; prob.num_vars()];
        enumerate_int_assignments_rec(0, &int_cols, &mut cur, &mut results);
        results
    }

    fn collect_feasible_int_assignments(prob: &MipProblem, lp: &LpProblem) -> Vec<Vec<f64>> {
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let has_cont = prob.vars.iter().any(|v| v.var_type == VarType::Continuous);
        let assignments = enumerate_int_assignments(prob);
        if !has_cont {
            return assignments
                .into_iter()
                .filter(|x| {
                    prob.rows.iter().all(|row| {
                        let lhs: f64 = row
                            .cols
                            .iter()
                            .zip(row.vals.iter())
                            .map(|(&c, &a)| a * x[c.as_usize()])
                            .sum();
                        lhs >= row.lhs - 1e-8 && lhs <= row.rhs + 1e-8
                    })
                })
                .collect();
        }
        let mut solver = DualSimplexSolver::new(lp, true);
        let cfg = LpConfig::default();
        let mut lb = lp.col_lb.clone();
        let mut ub = lp.col_ub.clone();
        let mut feasible_ints = Vec::new();
        for x_int in assignments {
            lb.copy_from_slice(&lp.col_lb);
            ub.copy_from_slice(&lp.col_ub);
            for (j, v) in prob.vars.iter().enumerate() {
                if matches!(v.var_type, VarType::Binary | VarType::Integer) {
                    lb[j] = x_int[j];
                    ub[j] = x_int[j];
                }
            }
            let sol = solver.solve_with_bounds(&lb, &ub, None, &cfg);
            if sol.status == LpStatus::Optimal {
                feasible_ints.push(x_int);
            }
        }
        feasible_ints
    }

    fn verify_cuts_over_full_mixed_integer_region(
        prob: &MipProblem,
        base_lp: &LpProblem,
        cuts: &[GlobalCut],
        feasible_ints: &[Vec<f64>],
    ) {
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let has_cont = prob.vars.iter().any(|v| v.var_type == VarType::Continuous);
        if !has_cont {
            verify_cuts_against_all_feasible(&prob.name, cuts, feasible_ints);
            return;
        }
        let cfg = LpConfig::default();
        let mut lb = base_lp.col_lb.clone();
        let mut ub = base_lp.col_ub.clone();
        for (cut_idx, gc) in cuts.iter().enumerate() {
            let cut = gc.cut();
            let mut max_lp = base_lp.clone();
            max_lp.obj.fill(0.0);
            max_lp.min_obj_offset = 0.0;
            for (&c, &a) in cut.cols.iter().zip(cut.vals.iter()) {
                max_lp.obj[c] = -a;
            }
            let mut solver = DualSimplexSolver::new(&max_lp, true);
            for (int_idx, x_int) in feasible_ints.iter().enumerate() {
                lb.copy_from_slice(&base_lp.col_lb);
                ub.copy_from_slice(&base_lp.col_ub);
                for (j, v) in prob.vars.iter().enumerate() {
                    if matches!(v.var_type, VarType::Binary | VarType::Integer) {
                        lb[j] = x_int[j];
                        ub[j] = x_int[j];
                    }
                }
                let sol = solver.solve_with_bounds(&lb, &ub, None, &cfg);
                assert_eq!(
                    sol.status,
                    LpStatus::Optimal,
                    "model={} cut#{cut_idx} family={} non-optimal continuous max on feasible int#{int_idx} (status={:?})",
                    prob.name,
                    cut.family,
                    sol.status,
                );
                let max_lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &a)| a * sol.primal[c])
                    .sum();
                assert!(
                    max_lhs <= cut.rhs + 1e-7,
                    "model={} cut#{cut_idx} family={} VIOLATED continuous completion of int#{int_idx} (max_lhs={max_lhs} > rhs={}): x={:?}",
                    prob.name,
                    cut.family,
                    cut.rhs,
                    sol.primal,
                );
            }
        }
    }

    fn verify_cuts_against_all_feasible(
        model_name: &str,
        cuts: &[GlobalCut],
        all_feasible: &[Vec<f64>],
    ) {
        for (cut_idx, gc) in cuts.iter().enumerate() {
            let cut = gc.cut();
            for (sol_idx, x) in all_feasible.iter().enumerate() {
                let lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &a)| a * x[c])
                    .sum();
                assert!(
                    lhs <= cut.rhs + 1e-7,
                    "model={model_name} cut#{cut_idx} family={} VIOLATED global feasible solution#{sol_idx} (lhs={lhs} > rhs={}): x={x:?}",
                    cut.family,
                    cut.rhs,
                );
            }
        }
    }

    fn pick_most_frac_int(prob: &MipProblem, primal: &[f64]) -> Option<usize> {
        prob.vars
            .iter()
            .enumerate()
            .filter(|(j, v)| {
                matches!(v.var_type, VarType::Binary | VarType::Integer)
                    && (primal[*j] - primal[*j].round()).abs() > 1e-4
            })
            .max_by(|(ja, _), (jb, _)| {
                let fa = (primal[*ja] - primal[*ja].floor())
                    .min(1.0 - (primal[*ja] - primal[*ja].floor()));
                let fb = (primal[*jb] - primal[*jb].floor())
                    .min(1.0 - (primal[*jb] - primal[*jb].floor()));
                fa.total_cmp(&fb).then_with(|| jb.cmp(ja))
            })
            .map(|(j, _)| j)
    }

    fn run_exhaustive_tree_fresh_for_model(
        prob: &MipProblem,
        toggles: &SolverToggles,
    ) -> (usize, usize) {
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(prob, None, None);
        let orig_num_rows = base_lp.num_rows;
        let feasible_ints = collect_feasible_int_assignments(prob, &base_lp);
        assert!(!feasible_ints.is_empty(), "model {} infeasible", prob.name);

        let policy = CutPolicy {
            tree_fresh_min_efficacy: 1e-3,
            ..CutPolicy::default()
        };
        let mut cache = RootCutCache::new(0, policy);
        cache.ensure_generation(0, orig_num_rows);
        let mut cur_lp = base_lp.clone();
        let mut active_cuts: Vec<CutId> = Vec::new();
        let mut generated: Vec<GlobalCut> = Vec::new();
        let mut tel = SubsystemTelemetry::default();
        let lp_cfg = LpConfig::default();
        let mut queue = std::collections::VecDeque::from([(
            0u32,
            base_lp.col_lb.clone(),
            base_lp.col_ub.clone(),
        )]);
        let (mut gmi_cnt, mut struct_cnt, mut visited) = (0usize, 0usize, 0usize);
        while let Some((depth, lb, ub)) = queue.pop_front() {
            if visited >= 48 {
                break;
            }
            visited += 1;
            let mut solver = DualSimplexSolver::new(&cur_lp, true);
            let sol = solver.solve_with_bounds(&lb, &ub, None, &lp_cfg);
            if sol.status != LpStatus::Optimal {
                continue;
            }
            if depth >= 1 {
                let gmi = Some(TreeFreshGmiInput {
                    basis: &sol.basis,
                    node_lb: &lb,
                    node_ub: &ub,
                });
                let ctx = TreeFreshSepCtx {
                    orig_problem: prob,
                    reduced: prob,
                    map: &map,
                    lp: &cur_lp,
                    orig_num_rows,
                    active_cuts: &active_cuts,
                    primal: &sol.primal,
                    gmi,
                    preselected: &[],
                    lp_bounds_scope: CutScope::Global,
                    cur_inc_min_obj: None,
                    toggles,
                    debug_sol: None,
                    max_add: 8,
                };
                let res = separate_tree_fresh_cuts(&mut cache, &ctx, &mut tel);
                let (mut batch, mut new_gcs) = (Vec::new(), Vec::new());
                for gc in res.selected.into_iter().chain(res.unselected) {
                    assert_eq!(gc.scope(), CutScope::Global);
                    if gc.cut().family == Component::Gmi.as_str() {
                        gmi_cnt += 1;
                    } else {
                        struct_cnt += 1;
                    }
                    generated.push(gc.clone());
                    if batch.len() < 2 && active_cuts.len() + batch.len() < 12 {
                        batch.push((
                            gc.cut().cols.clone(),
                            gc.cut().vals.clone(),
                            f64::NEG_INFINITY,
                            gc.cut().rhs,
                        ));
                        new_gcs.push(gc);
                    }
                }
                if !batch.is_empty() {
                    let first_row = cur_lp.num_rows;
                    let added = cur_lp.add_rows_batch(&batch);
                    for (k, gc) in new_gcs.into_iter().take(added).enumerate() {
                        active_cuts.push(cache.pool.insert_in_lp(gc, first_row + k, true));
                    }
                }
            }
            if depth < 4
                && let Some(bv) = pick_most_frac_int(prob, &sol.primal)
            {
                push_test_branch_children(&mut queue, depth, lb, ub, bv, sol.primal[bv]);
            }
        }
        verify_cuts_over_full_mixed_integer_region(prob, &base_lp, &generated, &feasible_ints);
        (gmi_cnt, struct_cnt)
    }

    fn push_test_branch_children(
        queue: &mut std::collections::VecDeque<(u32, Vec<f64>, Vec<f64>)>,
        depth: u32,
        lb: Vec<f64>,
        ub: Vec<f64>,
        bv: usize,
        v: f64,
    ) {
        let (mut ub_dn, mut lb_up) = (ub.clone(), lb.clone());
        ub_dn[bv] = ub_dn[bv].min(v.floor());
        lb_up[bv] = lb_up[bv].max(v.ceil());
        if lb[bv] <= ub_dn[bv] + 1e-9 {
            queue.push_back((depth + 1, lb, ub_dn));
        }
        if lb_up[bv] <= ub[bv] + 1e-9 {
            queue.push_back((depth + 1, lb_up, ub));
        }
    }

    #[test]
    fn exhaustive_small_mip_tree_fresh_cuts_valid_across_all_integer_solutions_and_sibling_subtrees()
     {
        let models = build_12_exhaustive_small_mips();
        assert_eq!(models.len(), 12);
        let toggles = SolverToggles::default();
        let (mut total_gmi, mut total_structural) = (0usize, 0usize);
        for prob in &models {
            let (g, s) = run_exhaustive_tree_fresh_for_model(prob, &toggles);
            total_gmi += g;
            total_structural += s;
        }
        assert!(total_gmi + total_structural >= 20);
        assert!(total_gmi >= 5);
        assert!(total_structural >= 5);
    }

    fn run_certified_gmi_case(
        lp: &LpProblem,
        node_lb: &[f64],
        node_ub: &[f64],
        row_scopes: &[CutScope],
    ) -> (Vec<GlobalCut>, crate::lp::LpSolution) {
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let mut solver = DualSimplexSolver::new(lp, true);
        let sol = solver.solve_with_bounds(node_lb, node_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        let is_int = vec![true; lp.num_cols];
        let is_bin = vec![false; lp.num_cols];
        let row_is_int_slack = vec![true; lp.num_rows];
        let vubs = vec![None; lp.num_cols];
        let ctx = CutContext {
            lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 10,
        };
        let guard = GlobalGmiGuard {
            global_lb: &lp.col_lb,
            global_ub: &lp.col_ub,
            node_lb,
            node_ub,
            row_scopes,
            base_scope: CutScope::Global,
            cur_inc_min_obj: None,
            max_frac_rows: 10,
        };
        let mut certified = Vec::new();
        separate_gmi_cuts_global_certified(&ctx, &sol.basis, &guard, &mut certified);
        (certified, sol)
    }

    #[test]
    fn global_gmi_guard_rejects_local_bound_nonbasic_and_local_source_rows() {
        use crate::cuts::gmi::separate_gmi_cuts;

        let prob = make_mip_from_rows(
            "local_gmi_reject",
            &[
                (VarType::Integer, 0.0, 5.0, 1.0),
                (VarType::Integer, 0.0, 5.0, -3.0),
            ],
            &[(
                RowSense::Le,
                f64::NEG_INFINITY,
                5.0,
                vec![(0, 1.0), (1, 2.0)],
            )],
        );
        let lp = LpProblem::from_mip(&prob, None, None);

        let (cert_lb, sol_lb) =
            run_certified_gmi_case(&lp, &[2.0, 0.0], &[5.0, 5.0], &[CutScope::Global]);
        assert!((sol_lb.primal[0] - 2.0).abs() < 1e-6 && (sol_lb.primal[1] - 1.5).abs() < 1e-6);
        assert_eq!(cert_lb.len(), 0);
        let mut local_lp = lp.clone();
        local_lp.col_lb = vec![2.0, 0.0];
        let mut unguarded = Vec::new();
        separate_gmi_cuts(
            &CutContext {
                lp: &local_lp,
                primal: &sol_lb.primal,
                is_int: &[true, true],
                is_bin: &[false, false],
                row_is_int_slack: &[true],
                vubs: &[None, None],
                vlbs: &[],
                orig_num_rows: 1,
                max_cut_nnz: 10,
            },
            &sol_lb.basis,
            &mut unguarded,
        );
        assert!(!unguarded.is_empty());

        let (cert_fix, _) =
            run_certified_gmi_case(&lp, &[2.0, 0.0], &[2.0, 5.0], &[CutScope::Global]);
        assert_eq!(cert_fix.len(), 0);

        let (cert_ok, _) = run_certified_gmi_case(&lp, &lp.col_lb, &lp.col_ub, &[CutScope::Global]);
        assert!(!cert_ok.is_empty());
        let (cert_local_row, _) =
            run_certified_gmi_case(&lp, &lp.col_lb, &lp.col_ub, &[CutScope::Local(NodeId(7))]);
        assert_eq!(cert_local_row.len(), 0);
    }

    #[test]
    fn finalize_with_global_bounds_never_drops_tiny_coeff_against_local_bounds() {
        use crate::cuts::pool::finalize_and_filter_cut_with_bounds;

        let global_lb = [0.0, -1e10];
        let global_ub = [2.0, 1e10];
        let local_lb = [0.0, 1e9];
        let primal = [1.8, 1e9];
        let dense = [1.0, 5e-11];
        let indices = [0usize, 1usize];

        let global_cut = finalize_and_filter_cut_with_bounds(
            &global_lb, &global_ub, &primal, &indices, &dense, 1.0, 10,
        );
        assert!(global_cut.is_some());
        let Some(gc) = global_cut else {
            return;
        };
        assert_eq!(gc.cols, vec![0]);
        assert!(
            1.4 <= gc.rhs + 1e-9,
            "global-bound coeff drop must keep sibling solution x0=1.4 feasible (rhs={})",
            gc.rhs
        );

        let local_cut = finalize_and_filter_cut_with_bounds(
            &local_lb, &global_ub, &primal, &indices, &dense, 1.0, 10,
        );
        assert!(local_cut.is_some());
        if let Some(lc) = local_cut {
            assert!(
                lc.rhs < 1.0,
                "local-bound coeff drop would tighten rhs below 1.0 and cut off sibling (rhs={})",
                lc.rhs
            );
        }
    }

    fn assert_tiny_nonbasic_gmi_case(
        name: &str,
        z_ty: VarType,
        z_lb: f64,
        z_ub: f64,
        z_coeff: f64,
        z_opt: f64,
    ) {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let prob = make_mip_from_rows(
            name,
            &[
                (VarType::Integer, 0.0, 2.0, -1.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (z_ty, z_lb, z_ub, 0.0),
            ],
            &[(
                RowSense::Eq,
                5000.0,
                5000.0,
                vec![(0, 10_000.0), (1, 5000.0), (2, z_coeff)],
            )],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal, "case {name} LP not optimal");
        assert!(
            (sol.primal[0] - 0.5).abs() < 1e-6,
            "case {name} expected fractional x0=0.5, got {:?}",
            sol.primal
        );
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: vec![],
            postsolve_ops: vec![],
        };
        let mut cache = RootCutCache::new(0, CutPolicy::default());
        cache.ensure_generation(0, 1);
        let ctx = TreeFreshSepCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            orig_num_rows: 1,
            active_cuts: &[],
            primal: &sol.primal,
            gmi: Some(TreeFreshGmiInput {
                basis: &sol.basis,
                node_lb: &lp.col_lb,
                node_ub: &lp.col_ub,
            }),
            preselected: &[],
            lp_bounds_scope: CutScope::Global,
            cur_inc_min_obj: None,
            toggles: &SolverToggles::default(),
            debug_sol: None,
            max_add: 6,
        };
        let res = separate_tree_fresh_cuts(&mut cache, &ctx, &mut SubsystemTelemetry::default());
        let tree_cuts: Vec<GlobalCut> = res.selected.into_iter().chain(res.unselected).collect();
        verify_cuts_against_all_feasible(name, &tree_cuts, &[vec![0.0, 0.0, z_opt]]);

        let z_is_int = z_ty == VarType::Integer;
        let mut root_cuts = Vec::new();
        separate_gmi_cuts(
            &CutContext {
                lp: &lp,
                primal: &sol.primal,
                is_int: &[true, true, z_is_int],
                is_bin: &[false, false, false],
                row_is_int_slack: &[false],
                vubs: &[None, None, None],
                vlbs: &[],
                orig_num_rows: 1,
                max_cut_nnz: 10,
            },
            &sol.basis,
            &mut root_cuts,
        );
        let root_gcs: Vec<GlobalCut> = root_cuts.into_iter().map(GlobalCut::global).collect();
        verify_cuts_against_all_feasible(name, &root_gcs, &[vec![0.0, 0.0, z_opt]]);
    }

    #[test]
    fn gmi_tiny_nonbasic_large_range_tree_and_root_soundness() {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::lp::{Basis, VarStatus};

        let cases = [
            ("int_pos_bdd", VarType::Integer, 0.0, 1e12, 5e-9, 1e12),
            (
                "int_pos_unbdd",
                VarType::Integer,
                0.0,
                f64::INFINITY,
                5e-9,
                1e12,
            ),
            ("int_neg_bdd", VarType::Integer, -1e12, 0.0, -5e-9, -1e12),
            ("cont_pos_bdd", VarType::Continuous, 0.0, 1e12, 5e-9, 1e12),
            (
                "cont_pos_unbdd",
                VarType::Continuous,
                0.0,
                f64::INFINITY,
                5e-9,
                1e12,
            ),
        ];
        for (name, z_ty, z_lb, z_ub, z_coeff, z_opt) in cases {
            assert_tiny_nonbasic_gmi_case(name, z_ty, z_lb, z_ub, z_coeff, z_opt);
        }

        let free_prob = make_mip_from_rows(
            "free_var_tiny",
            &[
                (VarType::Integer, 0.0, 2.0, -1.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY, 0.0),
            ],
            &[(
                RowSense::Eq,
                5000.0,
                5000.0,
                vec![(0, 10_000.0), (1, 5000.0), (2, 5e-7)],
            )],
        );
        let free_lp = LpProblem::from_mip(&free_prob, None, None);
        let free_basis = Basis {
            basic_vars: vec![0],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::AT_LOWER,
                VarStatus::ZERO,
                VarStatus::FIXED,
            ],
            dse_weights: None,
        };
        let free_primal = [0.5, 0.0, 0.0];
        let free_ctx = CutContext {
            lp: &free_lp,
            primal: &free_primal,
            is_int: &[true, true, false],
            is_bin: &[false, false, false],
            row_is_int_slack: &[false],
            vubs: &[None, None, None],
            vlbs: &[],
            orig_num_rows: 1,
            max_cut_nnz: 10,
        };
        let mut root_free = Vec::new();
        separate_gmi_cuts(&free_ctx, &free_basis, &mut root_free);
        assert!(root_free.is_empty());
        let mut cert_free = Vec::new();
        separate_gmi_cuts_global_certified(
            &free_ctx,
            &free_basis,
            &GlobalGmiGuard {
                global_lb: &free_lp.col_lb,
                global_ub: &free_lp.col_ub,
                node_lb: &free_lp.col_lb,
                node_ub: &free_lp.col_ub,
                row_scopes: &[CutScope::Global],
                base_scope: CutScope::Global,
                cur_inc_min_obj: None,
                max_frac_rows: 10,
            },
            &mut cert_free,
        );
        assert!(cert_free.is_empty());
    }

    fn assert_btran_or_lu_drop_gmi_case(
        name: &str,
        x_coeff: f64,
        w_bal: f64,
        w_link: f64,
        w_opt: f64,
        z_opt: f64,
    ) {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let y_coeff = 0.5 * x_coeff;
        let bal_rhs = y_coeff + w_bal;
        let prob = make_mip_from_rows(
            name,
            &[
                (VarType::Integer, 0.0, 2.0, -1.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (VarType::Integer, 0.0, w_opt + 1.0, 0.0),
                (VarType::Integer, 0.0, z_opt, 0.0),
            ],
            &[
                (
                    RowSense::Eq,
                    bal_rhs,
                    bal_rhs,
                    vec![(0, x_coeff), (1, y_coeff), (2, w_bal)],
                ),
                (
                    RowSense::Eq,
                    w_link,
                    w_link,
                    vec![(2, w_link), (3, -w_link)],
                ),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal, "case {name} LP not optimal");
        assert!(
            (sol.primal[0] - 0.5).abs() < 1e-6,
            "case {name} expected fractional x0=0.5, got {:?}",
            sol.primal
        );
        let x_opt = vec![0.0, 0.0, w_opt, z_opt];
        for r in 0..2 {
            let lhs: f64 = (lp.row_starts[r]..lp.row_starts[r + 1])
                .map(|k| lp.row_vals[k] * x_opt[lp.row_cols[k]])
                .sum();
            assert!(
                (lhs - lp.row_rhs[r]).abs() <= 1e-9,
                "witness infeasible on {name} row {r}: lhs={lhs} rhs={}",
                lp.row_rhs[r]
            );
        }

        let map = PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 2, 3],
            fixed_values: vec![],
            postsolve_ops: vec![],
        };
        let mut cache = RootCutCache::new(0, CutPolicy::default());
        cache.ensure_generation(0, 2);
        let ctx = TreeFreshSepCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            orig_num_rows: 2,
            active_cuts: &[],
            primal: &sol.primal,
            gmi: Some(TreeFreshGmiInput {
                basis: &sol.basis,
                node_lb: &lp.col_lb,
                node_ub: &lp.col_ub,
            }),
            preselected: &[],
            lp_bounds_scope: CutScope::Global,
            cur_inc_min_obj: None,
            toggles: &SolverToggles::default(),
            debug_sol: None,
            max_add: 6,
        };
        let res = separate_tree_fresh_cuts(&mut cache, &ctx, &mut SubsystemTelemetry::default());
        let tree_cuts: Vec<GlobalCut> = res.selected.into_iter().chain(res.unselected).collect();
        verify_cuts_against_all_feasible(name, &tree_cuts, std::slice::from_ref(&x_opt));

        let mut root_cuts = Vec::new();
        separate_gmi_cuts(
            &CutContext {
                lp: &lp,
                primal: &sol.primal,
                is_int: &[true; 4],
                is_bin: &[false; 4],
                row_is_int_slack: &[false, true],
                vubs: &[None; 4],
                vlbs: &[],
                orig_num_rows: 2,
                max_cut_nnz: 60,
            },
            &sol.basis,
            &mut root_cuts,
        );
        let root_gcs: Vec<GlobalCut> = root_cuts.into_iter().map(GlobalCut::global).collect();
        verify_cuts_against_all_feasible(name, &root_gcs, &[x_opt]);
    }

    #[test]
    fn gmi_btran_small_multiplier_root_and_tree_soundness() {
        assert_btran_or_lu_drop_gmi_case(
            "small_btran",
            1_048_576.0,
            0.000_976_562_5,
            2_097_152.0,
            536_870_913.0,
            536_870_912.0,
        );
    }

    #[test]
    fn gmi_lu_factorize_small_multiplier_root_and_tree_soundness() {
        let w_bal = 2.0_f64.powi(-20);
        let w_link = 2.0_f64.powi(35);
        let z_opt = 2.0_f64.powi(39);
        assert_btran_or_lu_drop_gmi_case(
            "small_lu_mult",
            1_048_576.0,
            w_bal,
            w_link,
            z_opt + 1.0,
            z_opt,
        );

        let w_bal_tiny = 2.0_f64.powi(-52);
        let z_opt_exact = 2.0_f64.powi(52);
        assert_btran_or_lu_drop_gmi_case(
            "small_lu_input_entry",
            2.0,
            w_bal_tiny,
            1.0,
            z_opt_exact + 1.0,
            z_opt_exact,
        );
    }

    #[test]
    fn gmi_three_row_extreme_scale_chain_root_and_tree_soundness() {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let w1_bal = 2.0_f64.powi(-10);
        let w1_link = 2.0_f64.powi(10);
        let w2_link = 2.0_f64.powi(15);
        let z_opt = 2.0_f64.powi(29);
        let prob = make_mip_from_rows(
            "chain3_extreme",
            &[
                (VarType::Integer, 0.0, 2.0, -1.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
            ],
            &[
                (
                    RowSense::Eq,
                    524_288.0 + w1_bal,
                    524_288.0 + w1_bal,
                    vec![(0, 1_048_576.0), (1, 524_288.0), (2, w1_bal)],
                ),
                (
                    RowSense::Eq,
                    w1_link,
                    w1_link,
                    vec![(2, w1_link), (3, -w1_link)],
                ),
                (RowSense::Eq, 0.0, 0.0, vec![(3, w2_link), (4, -w2_link)]),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.primal[0] - 0.5).abs() < 1e-6);
        let x_opt = vec![0.0, 0.0, z_opt + 1.0, z_opt, z_opt];

        let map = PresolveMap {
            orig_num_vars: 5,
            reduced_to_orig: vec![0, 1, 2, 3, 4],
            fixed_values: vec![],
            postsolve_ops: vec![],
        };
        let mut cache = RootCutCache::new(0, CutPolicy::default());
        cache.ensure_generation(0, 3);
        let ctx = TreeFreshSepCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            orig_num_rows: 3,
            active_cuts: &[],
            primal: &sol.primal,
            gmi: Some(TreeFreshGmiInput {
                basis: &sol.basis,
                node_lb: &lp.col_lb,
                node_ub: &lp.col_ub,
            }),
            preselected: &[],
            lp_bounds_scope: CutScope::Global,
            cur_inc_min_obj: None,
            toggles: &SolverToggles::default(),
            debug_sol: None,
            max_add: 6,
        };
        let res = separate_tree_fresh_cuts(&mut cache, &ctx, &mut SubsystemTelemetry::default());
        let tree_cuts: Vec<GlobalCut> = res.selected.into_iter().chain(res.unselected).collect();
        verify_cuts_against_all_feasible("chain3_tree", &tree_cuts, std::slice::from_ref(&x_opt));

        let mut root_cuts = Vec::new();
        separate_gmi_cuts(
            &CutContext {
                lp: &lp,
                primal: &sol.primal,
                is_int: &[true; 5],
                is_bin: &[false; 5],
                row_is_int_slack: &[false, true, true],
                vubs: &[None; 5],
                vlbs: &[],
                orig_num_rows: 3,
                max_cut_nnz: 60,
            },
            &sol.basis,
            &mut root_cuts,
        );
        let root_gcs: Vec<GlobalCut> = root_cuts.into_iter().map(GlobalCut::global).collect();
        verify_cuts_against_all_feasible("chain3_root", &root_gcs, &[x_opt]);
    }

    #[test]
    fn gmi_unbounded_extreme_coeff_rounding_counterexample_rejected() {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let c_w = 2.0_f64.powi(52) - 1.0;
        let c_z = 2.0_f64.powi(53) - 1.0;
        let prob = make_mip_from_rows(
            "unbdd_extreme_round",
            &[
                (VarType::Integer, 0.0, f64::INFINITY, -1.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
            ],
            &[
                (
                    RowSense::Eq,
                    -0.5,
                    -0.5,
                    vec![(0, -1.0), (1, 0.5), (2, 0.5)],
                ),
                (RowSense::Eq, 0.0, 0.0, vec![(2, c_w), (3, -c_z)]),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.primal[0] - 0.5).abs() < 1e-6);
        let x_opt = vec![2.0_f64.powi(52), 0.0, c_z, c_w];

        let (cert, _) = run_certified_gmi_case(&lp, &lp.col_lb, &lp.col_ub, &[CutScope::Global; 2]);
        verify_cuts_against_all_feasible("unbdd_extreme_tree", &cert, std::slice::from_ref(&x_opt));

        let mut root_cuts = Vec::new();
        separate_gmi_cuts(
            &CutContext {
                lp: &lp,
                primal: &sol.primal,
                is_int: &[true; 4],
                is_bin: &[false; 4],
                row_is_int_slack: &[false, true],
                vubs: &[None; 4],
                vlbs: &[],
                orig_num_rows: 2,
                max_cut_nnz: 60,
            },
            &sol.basis,
            &mut root_cuts,
        );
        let root_gcs: Vec<GlobalCut> = root_cuts.into_iter().map(GlobalCut::global).collect();
        verify_cuts_against_all_feasible("unbdd_extreme_root", &root_gcs, &[x_opt]);
    }

    fn check_root_and_certified_gmi_valid(
        name: &str,
        prob: &MipProblem,
        row_is_int_slack: &[bool],
        witness: Option<&[f64]>,
    ) {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};

        let lp = LpProblem::from_mip(prob, None, None);
        let n = lp.num_cols;
        let is_int: Vec<bool> = prob
            .vars
            .iter()
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        let is_bin = vec![false; n];
        let vubs = vec![None; n];
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        let ctx = CutContext {
            lp: &lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let scopes = vec![CutScope::Global; lp.num_rows];
        let guard = GlobalGmiGuard {
            global_lb: &lp.col_lb,
            global_ub: &lp.col_ub,
            node_lb: &lp.col_lb,
            node_ub: &lp.col_ub,
            row_scopes: &scopes,
            base_scope: CutScope::Global,
            cur_inc_min_obj: None,
            max_frac_rows: 10,
        };
        let mut cert = Vec::new();
        separate_gmi_cuts_global_certified(&ctx, &sol.basis, &guard, &mut cert);
        let mut root = Vec::new();
        separate_gmi_cuts(&ctx, &sol.basis, &mut root);
        let root_gcs: Vec<GlobalCut> = root.into_iter().map(GlobalCut::global).collect();
        if let Some(x) = witness {
            let x_vec = x.to_vec();
            verify_cuts_against_all_feasible(name, &cert, std::slice::from_ref(&x_vec));
            verify_cuts_against_all_feasible(name, &root_gcs, &[x_vec]);
        } else {
            assert!(cert.is_empty(), "{name} certified GMI not empty: {cert:?}");
            assert!(
                root_gcs.is_empty(),
                "{name} root GMI not empty: {root_gcs:?}"
            );
        }
    }

    #[test]
    fn gmi_rejects_uncertified_primal_residual_rhs() {
        let prob = make_mip_from_rows(
            "gmi_primal_resid_rhs",
            &[
                (VarType::Integer, 0.0, 2.0, -1.0),
                (VarType::Integer, 0.0, 2.0, 10.0),
                (VarType::Integer, 0.0, 2.0_f64.powi(51) + 2.0, 0.0),
                (VarType::Integer, 0.0, 1.0, 10.0),
                (VarType::Integer, 0.0, 2.0_f64.powi(51), 10.0),
            ],
            &[
                (
                    RowSense::Eq,
                    2.0_f64.powi(-24),
                    2.0_f64.powi(-24),
                    vec![
                        (0, 2.0_f64.powi(-23)),
                        (1, -2.0_f64.powi(-24)),
                        (2, 2.0_f64.powi(-75)),
                    ],
                ),
                (
                    RowSense::Eq,
                    2.0_f64.powi(51),
                    2.0_f64.powi(51),
                    vec![(2, 1.0), (3, -1.0), (4, 1.0)],
                ),
            ],
        );
        check_root_and_certified_gmi_valid(
            "gmi_primal_resid_rhs",
            &prob,
            &[false, true],
            Some(&[0.0, 0.0, 2.0_f64.powi(51), 0.0, 0.0]),
        );
    }

    #[test]
    fn gmi_rejects_unbounded_nonbasic_ulp_absorption() {
        let prob = make_mip_from_rows(
            "gmi_unbdd_ulp_absorb",
            &[
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
            ],
            &[
                (
                    RowSense::Eq,
                    0.0,
                    0.0,
                    vec![(0, 128.0), (1, -1.0), (2, 0.5), (3, 0.5)],
                ),
                (
                    RowSense::Eq,
                    1_048_576.0,
                    1_048_576.0,
                    vec![(3, 1_048_576.0), (0, -2.0_f64.powi(-25)), (4, 524_288.0)],
                ),
            ],
        );
        check_root_and_certified_gmi_valid(
            "gmi_unbdd_ulp_absorb",
            &prob,
            &[false, false],
            Some(&[2.0_f64.powi(45), 2.0_f64.powi(52) + 1.0, 0.0, 2.0, 0.0]),
        );
    }

    #[test]
    fn gmi_rejects_unbounded_1ulp_well_conditioned_rounding() {
        let prob = make_mip_from_rows(
            "gmi_unbdd_1ulp_well_cond",
            &[
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
                (VarType::Integer, 0.0, 2.0, 1.0),
            ],
            &[
                (RowSense::Eq, 0.0, 0.0, vec![(0, 0.5), (1, -1.0), (3, 0.5)]),
                (
                    RowSense::Eq,
                    49.0,
                    49.0,
                    vec![(0, 49.0), (2, -(98.0 + 2.0_f64.powi(-46))), (4, 49.0)],
                ),
            ],
        );
        check_root_and_certified_gmi_valid(
            "gmi_unbdd_1ulp_well_cond",
            &prob,
            &[false, false],
            None,
        );
    }

    #[test]
    fn gmi_unbounded_basic_residual_inexact_product_valid_at_witness() {
        for (tag, d, eps) in [
            ("unbdd_basic_zero_float_resid", 3.0, 2.0_f64.powi(-51)),
            ("unbdd_basic_nonzero_float_resid", 49.0, 2.0_f64.powi(-47)),
        ] {
            let prob = make_mip_from_rows(
                tag,
                &[
                    (VarType::Integer, 0.0, 2.0, -1.0),
                    (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                    (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                    (VarType::Integer, 0.0, 2.0, 10.0),
                    (VarType::Integer, 0.0, 2.0, 10.0),
                    (VarType::Integer, 0.0, f64::INFINITY, 0.0),
                    (VarType::Integer, 0.0, 2.0, 10.0),
                ],
                &[
                    (
                        RowSense::Eq,
                        0.5,
                        0.5,
                        vec![(0, 1.0), (1, 0.5), (2, -0.5), (3, -0.5)],
                    ),
                    (
                        RowSense::Eq,
                        0.0,
                        0.0,
                        vec![(1, d), (2, -(d + eps)), (4, d)],
                    ),
                    (RowSense::Eq, 1.0, 1.0, vec![(2, 1.0), (5, -1.0), (6, 1.0)]),
                ],
            );
            let x2 = d / eps;
            let witness = [0.0, x2 + 1.0, x2, 0.0, 0.0, x2 - 1.0, 0.0];
            check_root_and_certified_gmi_valid(tag, &prob, &[false, false, true], Some(&witness));
        }
    }

    #[test]
    fn gmi_rejects_bounded_shifted_domain_basic_residual() {
        let b0 = 6_442_450_944.0_f64;
        let prob = make_mip_from_rows(
            "bounded_shifted_basic_resid",
            &[
                (VarType::Integer, 0.0, 2.0, -1.0),
                (VarType::Integer, 0.0, 1.0, 1.0),
                (VarType::Integer, 0.0, 2.0, 10_000.0),
                (VarType::Integer, 0.0, 2.0, 10.0),
                (VarType::Continuous, b0 - 1.0, b0 + 1.0, 0.0),
                (VarType::Continuous, b0 - 1.0, b0 + 1.0, 0.0),
                (VarType::Continuous, b0, b0 + 1.0, 0.0),
            ],
            &[
                (
                    RowSense::Eq,
                    2.0_f64.powi(-8),
                    2.0_f64.powi(-8),
                    vec![
                        (0, 1.0),
                        (1, 2.0_f64.powi(-8) - 2.0_f64.powi(-21)),
                        (4, 0.5),
                        (5, -0.5),
                    ],
                ),
                (
                    RowSense::Eq,
                    0.0,
                    0.0,
                    vec![(4, 3.0), (5, -(3.0 + 2.0_f64.powi(-51))), (2, 3.0)],
                ),
                (RowSense::Eq, 0.0, 0.0, vec![(5, 1.0), (6, -1.0), (3, 1.0)]),
            ],
        );
        let witness = [
            0.0,
            1.0,
            0.0,
            0.0,
            b0 + (b0 * 2.0_f64.powi(-51)) / 3.0,
            b0,
            b0,
        ];
        check_root_and_certified_gmi_valid(
            "bounded_shifted_basic_resid",
            &prob,
            &[false, false, false],
            Some(&witness),
        );
    }
}
