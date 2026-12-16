//! Sound root cutting-plane separators (GMI, VUB-substituted c-MIR, flow-cover,
//! knapsack-cover, and zero-half) with fast O(nnz) orthogonality filtering and inactive-cut purging.
//!
//! Every generated cut is:
//! 1. Derived in unscaled original-reduced space with exact safe rounding/drop relaxation.
//! 2. Filtered for numerical conditioning (coefficient dynamic range, sparsity, efficacy, orthogonality).
//! 3. Verified live against `DebugSolution` under `--features paranoia` before being added.

mod clique;
mod cmir;
mod cmir_agg;
mod cover;
mod flow_cover;
mod gmi;
mod implied_bound;
mod manage;
mod pool;
mod zero_half;

use crate::budget::{Budget, Timer};
use crate::cuts::clique::{CliqueGraph, separate_clique_cuts};
use crate::cuts::cmir::separate_cmir_cuts;
use crate::cuts::cover::separate_knapsack_cover_cuts;
use crate::cuts::flow_cover::separate_flow_cover_cuts;
use crate::cuts::gmi::separate_gmi_cuts;
use crate::cuts::implied_bound::{ImpliedBoundTable, separate_implied_bound_cuts};
use crate::cuts::manage::{
    MAX_CUT_INACTIVE_AGE, purge_aged_cuts, revert_appended_rows, update_cut_ages,
};
use crate::cuts::pool::{
    CutContext, compute_cut_score, detect_integer_slack_rows, detect_vubs, eval_min_obj,
    select_fair_orthogonal_cuts,
};
use crate::cuts::zero_half::separate_zero_half_cuts;
use crate::index::ColIdx;
use crate::lp::{Basis, LpConfig, LpProblem, LpStatus, solve_lp_with_basis};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::stats::SubsystemTelemetry;
use crate::toggles::{Component, SolverToggles};

const GMI_FRAC_MIN: f64 = 2e-3;
const GMI_FRAC_MAX: f64 = 1.0 - 2e-3;
const CMIR_FRAC_MIN: f64 = 1e-4;
const CMIR_FRAC_MAX: f64 = 1.0 - 1e-4;
const MIN_EFFICACY: f64 = 5e-4;
const MAX_DYN_RANGE: f64 = 1e5;
const MAX_COSINE_SIM: f64 = 0.90;
const DROP_COEFF_TOL: f64 = 1e-10;
const RHS_SAFETY_EPS: f64 = 1e-8;
const MAX_STALL_ROUNDS_BASE: usize = 2;
const MAX_STALL_ROUNDS_DEGEN: usize = 8;
const PRIMAL_MOVE_TOL: f64 = 1e-4;
const MAX_STALL_LP_ITERS: u64 = 12_000;
const MAX_STALL_TIME_FRAC: f64 = 0.65;

/// A validated linear cutting plane `sum_k vals[k] * x[cols[k]] <= rhs` in reduced variable space.
#[derive(Debug, Clone)]
pub struct Cut {
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
    pub rhs: f64,
    pub efficacy: f64,
    pub norm: f64,
    pub family: &'static str,
}

/// Configuration for the root cutting-plane loop.
#[derive(Debug, Clone)]
pub struct CutConfig {
    pub max_rounds: usize,
    pub max_cuts_per_round: usize,
    pub max_active_cuts: usize,
    pub time_budget_s: f64,
    pub seed: u64,
    pub budget: Budget,
    pub toggles: SolverToggles,
}

impl Default for CutConfig {
    fn default() -> Self {
        Self {
            max_rounds: 16,
            max_cuts_per_round: 60,
            max_active_cuts: 300,
            time_budget_s: 1.5,
            seed: 42,
            budget: Budget::wall_clock(1.5),
            toggles: SolverToggles::default(),
        }
    }
}

/// Read-only environment passed into [`run_root_cut_loop`].
#[derive(Debug)]
pub struct CutEnv<'a> {
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub debug_sol: Option<&'a DebugSolution>,
    pub cut_cfg: &'a CutConfig,
}

/// Detected Variable Upper Bound `x_cont <= coeff * x_bin + const_ub` (`coeff > 0`, `x_bin` binary).
#[derive(Debug, Clone, Copy)]
pub(super) struct VubInfo {
    pub(super) bin_col: usize,
    pub(super) coeff: f64,
    pub(super) const_ub: f64,
}

struct RootCutPrecomp {
    orig_num_rows: usize,
    max_cut_nnz: usize,
    obj_norm: f64,
    is_int: Vec<bool>,
    is_bin: Vec<bool>,
    row_is_int_slack: Vec<bool>,
    vubs: Vec<Option<VubInfo>>,
    clique_graph: CliqueGraph,
    implied_bounds: ImpliedBoundTable,
    cos_work: Vec<f64>,
}

impl RootCutPrecomp {
    fn build(reduced: &MipProblem, lp: &LpProblem, orig_num_rows: usize) -> Option<Self> {
        let is_int: Vec<bool> = reduced
            .vars
            .iter()
            .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
            .collect();
        if !is_int.iter().any(|&b| b) {
            return None;
        }
        let is_bin: Vec<bool> = reduced
            .vars
            .iter()
            .enumerate()
            .map(|(j, v)| {
                v.var_type == VarType::Binary && lp.col_lb[j] >= -1e-9 && lp.col_ub[j] <= 1.0 + 1e-9
            })
            .collect();
        let obj_norm = lp.obj.iter().map(|c| c * c).sum::<f64>().sqrt();
        let clique_graph = CliqueGraph::build(lp, &is_int, orig_num_rows);
        let implied_bounds = ImpliedBoundTable::build(lp, &is_int, orig_num_rows);
        Some(Self {
            orig_num_rows,
            max_cut_nnz: (lp.num_cols / 3).clamp(60, 180),
            obj_norm,
            row_is_int_slack: detect_integer_slack_rows(lp, &is_int),
            vubs: detect_vubs(reduced, lp),
            clique_graph,
            implied_bounds,
            is_int,
            is_bin,
            cos_work: vec![0.0_f64; lp.num_cols],
        })
    }
}

fn max_primal_diff(old_primal: &[f64], new_primal: &[f64]) -> f64 {
    old_primal
        .iter()
        .zip(new_primal.iter())
        .map(|(&a, &b)| (b - a).abs())
        .fold(0.0_f64, f64::max)
}

fn fractionality_stats(primal: &[f64], is_int: &[bool]) -> (usize, f64) {
    let mut frac_count = 0usize;
    let mut total_frac = 0.0_f64;
    for (&x, &is_i) in primal.iter().zip(is_int.iter()) {
        if !is_i {
            continue;
        }
        let dist = (x - x.round()).abs();
        if dist > 1e-6 {
            frac_count += 1;
            total_frac += dist;
        }
    }
    (frac_count, total_frac)
}

struct CutLoopState {
    cur_primal: Vec<f64>,
    prev_obj: f64,
    best_frac_count: usize,
    best_total_frac: f64,
    stall_rounds: usize,
    frac_stall_rounds: usize,
    stall_lp_iters: u64,
    total_applied: usize,
    cut_age: Vec<u16>,
}

impl CutLoopState {
    fn new(lp: &LpProblem, initial_primal: &[f64], is_int: &[bool], orig_num_rows: usize) -> Self {
        let (best_frac_count, best_total_frac) = fractionality_stats(initial_primal, is_int);
        Self {
            cur_primal: initial_primal.to_vec(),
            prev_obj: eval_min_obj(lp, initial_primal),
            best_frac_count,
            best_total_frac,
            stall_rounds: 0,
            frac_stall_rounds: 0,
            stall_lp_iters: 0,
            total_applied: 0,
            cut_age: vec![0; lp.num_rows.saturating_sub(orig_num_rows)],
        }
    }

    fn should_continue_after_optimal(
        &mut self,
        new_obj: f64,
        primal_move: f64,
        round_iters: u64,
        is_int: &[bool],
        round_budget: &Budget,
        time_budget_s: f64,
    ) -> bool {
        let gain = new_obj - self.prev_obj;
        let rel_gain = gain / (1.0 + self.prev_obj.abs());
        self.prev_obj = new_obj;

        let (frac_count, total_frac) = fractionality_stats(&self.cur_primal, is_int);
        if frac_count == 0 {
            return false;
        }

        if rel_gain >= 1e-5 || gain >= 1e-5 {
            self.stall_rounds = 0;
            self.frac_stall_rounds = 0;
            self.stall_lp_iters = 0;
            self.best_frac_count = frac_count;
            self.best_total_frac = total_frac;
            return true;
        }

        let frac_improved = frac_count < self.best_frac_count
            || (self.best_total_frac - total_frac) > 1e-3 * (1.0 + self.best_total_frac);
        if frac_count < self.best_frac_count {
            self.best_frac_count = frac_count;
        }
        if total_frac < self.best_total_frac {
            self.best_total_frac = total_frac;
        }
        let vertex_moved = primal_move > PRIMAL_MOVE_TOL;

        self.stall_rounds += 1;
        self.stall_lp_iters = self.stall_lp_iters.saturating_add(round_iters);
        if frac_improved || vertex_moved {
            self.frac_stall_rounds = 0;
        } else {
            self.frac_stall_rounds += 1;
        }

        if self.stall_rounds >= MAX_STALL_ROUNDS_DEGEN
            || self.frac_stall_rounds >= MAX_STALL_ROUNDS_BASE
        {
            return false;
        }
        if self.stall_rounds >= MAX_STALL_ROUNDS_BASE
            && (self.stall_lp_iters > MAX_STALL_LP_ITERS
                || round_budget.elapsed_fraction(time_budget_s) > MAX_STALL_TIME_FRAC)
        {
            return false;
        }
        true
    }
}

fn record_accepted_families(
    telemetry: &mut SubsystemTelemetry,
    round_families: &[(&'static str, usize)],
    gain: f64,
    added: usize,
) {
    let denom = added as f64;
    for &(fam, cnt) in round_families {
        for _ in 0..cnt {
            telemetry.record_cut_applied(fam);
        }
        if gain > 0.0 && denom > 0.0 {
            telemetry.record_cut_bound_gain(fam, gain * (cnt as f64) / denom);
        }
    }
}

fn prepare_round_capacity(
    lp: &mut LpProblem,
    basis: &mut Basis,
    orig_num_rows: usize,
    cut_age: &mut Vec<u16>,
    cut_cfg: &CutConfig,
) -> bool {
    if lp.num_rows + cut_cfg.max_cuts_per_round > orig_num_rows + cut_cfg.max_active_cuts {
        purge_aged_cuts(lp, basis, orig_num_rows, Some(cut_age), 0);
    } else if lp.num_rows > orig_num_rows + 200 {
        purge_aged_cuts(lp, basis, orig_num_rows, Some(cut_age), 1);
    }
    lp.num_rows < orig_num_rows + cut_cfg.max_active_cuts
}

/// Runs multi-round root cutting planes on `lp`, updating `lp` and `basis` in place
/// and purging inactive cuts afterwards. Returns total number of cuts applied.
pub fn run_root_cut_loop(
    env: &CutEnv<'_>,
    lp: &mut LpProblem,
    basis: &mut Basis,
    initial_primal: &[f64],
    lp_iters: &mut u64,
    telemetry: &mut SubsystemTelemetry,
) -> usize {
    let round_budget = env.cut_cfg.budget.sub_budget(env.cut_cfg.time_budget_s);
    let n = lp.num_cols;
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    if n == 0 || orig_num_rows == 0 {
        return 0;
    }
    if lp.num_rows > orig_num_rows {
        purge_aged_cuts(lp, basis, orig_num_rows, None, 0);
    }
    let Some(mut pre) = RootCutPrecomp::build(env.reduced, lp, orig_num_rows) else {
        return 0;
    };

    let mut state = CutLoopState::new(lp, initial_primal, &pre.is_int, orig_num_rows);

    for round in 0..env.cut_cfg.max_rounds {
        if round_budget.is_time_exceeded() || round_budget.lp_iters_exceeded(*lp_iters) {
            break;
        }
        let max_lp_iters = round_budget.remaining_lp_iters(*lp_iters, 15_000) as u64;
        if max_lp_iters == 0
            || !prepare_round_capacity(lp, basis, orig_num_rows, &mut state.cut_age, env.cut_cfg)
        {
            break;
        }

        let prev_num_rows = lp.num_rows;
        let prev_trivially_infeasible = lp.trivially_infeasible;
        let (added, round_families) = separate_and_apply_round(
            env,
            &mut pre,
            lp,
            basis,
            &state.cur_primal,
            &round_budget,
            telemetry,
        );
        if added == 0 {
            break;
        }

        let lp_cfg = LpConfig {
            max_iters: max_lp_iters,
            time_limit_s: round_budget.lp_time_limit_s(env.cut_cfg.time_budget_s),
            seed: env.cut_cfg.seed.wrapping_add(round as u64),
            ..LpConfig::default()
        };
        let sol = solve_lp_with_basis(lp, basis, &lp_cfg);
        *lp_iters += sol.iters;
        telemetry.lp.merge(&sol.telemetry);

        match sol.status {
            LpStatus::Optimal => {
                let primal_move = max_primal_diff(&state.cur_primal, &sol.primal);
                *basis = sol.basis;
                state.cur_primal = sol.primal;
                state.total_applied += added;
                let new_obj = eval_min_obj(lp, &state.cur_primal);
                let gain = new_obj - state.prev_obj;
                record_accepted_families(telemetry, &round_families, gain, added);

                update_cut_ages(lp, basis, orig_num_rows, &mut state.cut_age);
                purge_aged_cuts(
                    lp,
                    basis,
                    orig_num_rows,
                    Some(&mut state.cut_age),
                    MAX_CUT_INACTIVE_AGE,
                );

                if !state.should_continue_after_optimal(
                    new_obj,
                    primal_move,
                    sol.iters,
                    &pre.is_int,
                    &round_budget,
                    env.cut_cfg.time_budget_s,
                ) {
                    break;
                }
            }
            LpStatus::Infeasible | LpStatus::DualCutoff => {
                state.total_applied += added;
                record_accepted_families(telemetry, &round_families, 0.0, added);
                return state.total_applied;
            }
            _ => {
                revert_appended_rows(lp, basis, prev_num_rows, prev_trivially_infeasible);
                state
                    .cut_age
                    .truncate(prev_num_rows.saturating_sub(orig_num_rows));
                break;
            }
        }
    }

    if lp.num_rows > orig_num_rows {
        purge_aged_cuts(lp, basis, orig_num_rows, Some(&mut state.cut_age), 0);
    }
    state.total_applied
}

fn verify_cuts_paranoia(env: &CutEnv<'_>, cuts: &[Cut], label: &str) {
    if let Some(dbg) = env.debug_sol {
        for cut in cuts {
            let orig_cols: Vec<ColIdx> = cut
                .cols
                .iter()
                .map(|&c| ColIdx(env.map.reduced_to_orig[c] as u32))
                .collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
        }
    }
}

fn separate_cut_pool(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    lp: &LpProblem,
    basis: &Basis,
    cur_primal: &[f64],
    round_budget: &Budget,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<Cut> {
    let ctx = CutContext {
        lp,
        primal: cur_primal,
        is_int: &pre.is_int,
        is_bin: &pre.is_bin,
        row_is_int_slack: &pre.row_is_int_slack,
        vubs: &pre.vubs,
        orig_num_rows: pre.orig_num_rows,
        max_cut_nnz: pre.max_cut_nnz,
    };
    let mut pool = Vec::new();
    let toggles = &env.cut_cfg.toggles;
    let any_cut_enabled = [
        Component::Cmir,
        Component::FlowCover,
        Component::KnapsackCover,
        Component::ZeroHalf,
        Component::Gmi,
    ]
    .iter()
    .any(|&c| toggles.is_enabled(c));

    let mut run_family = |pool: &mut Vec<Cut>,
                          enabled: bool,
                          fam: &'static str,
                          label: &'static str,
                          sep: &mut dyn FnMut(&mut Vec<Cut>)| {
        if !enabled {
            return;
        }
        let t = Timer::start();
        let mark = pool.len();
        sep(pool);
        for c in &mut pool[mark..] {
            c.family = fam;
        }
        verify_cuts_paranoia(env, &pool[mark..], label);
        telemetry.record_cut_generated(fam, (pool.len() - mark) as u64, t.elapsed_s());
    };

    run_family(
        &mut pool,
        toggles.is_enabled(Component::Cmir),
        Component::Cmir.as_str(),
        "root_cut_cmir",
        &mut |p| separate_cmir_cuts(&ctx, p),
    );
    run_family(
        &mut pool,
        toggles.is_enabled(Component::FlowCover),
        Component::FlowCover.as_str(),
        "root_cut_flow_cover",
        &mut |p| separate_flow_cover_cuts(&ctx, p),
    );
    run_family(
        &mut pool,
        toggles.is_enabled(Component::KnapsackCover),
        Component::KnapsackCover.as_str(),
        "root_cut_knapsack_cover",
        &mut |p| separate_knapsack_cover_cuts(&ctx, p),
    );
    run_family(
        &mut pool,
        any_cut_enabled && toggles.is_enabled(Component::Cliques),
        "clique",
        "root_cut_clique",
        &mut |p| separate_clique_cuts(&ctx, &pre.clique_graph, p),
    );
    run_family(
        &mut pool,
        any_cut_enabled,
        "implied_bound",
        "root_cut_implied_bound",
        &mut |p| separate_implied_bound_cuts(&ctx, &pre.implied_bounds, p),
    );
    run_family(
        &mut pool,
        toggles.is_enabled(Component::ZeroHalf),
        Component::ZeroHalf.as_str(),
        "root_cut_zero_half",
        &mut |p| separate_zero_half_cuts(&ctx, p),
    );
    if round_budget.elapsed_fraction(env.cut_cfg.time_budget_s) < 0.85 {
        run_family(
            &mut pool,
            toggles.is_enabled(Component::Gmi),
            Component::Gmi.as_str(),
            "root_cut_gmi",
            &mut |p| separate_gmi_cuts(&ctx, basis, p),
        );
    }
    pool
}

fn separate_and_apply_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    lp: &mut LpProblem,
    basis: &mut Basis,
    cur_primal: &[f64],
    round_budget: &Budget,
    telemetry: &mut SubsystemTelemetry,
) -> (usize, Vec<(&'static str, usize)>) {
    let pool = separate_cut_pool(env, pre, lp, basis, cur_primal, round_budget, telemetry);
    if pool.is_empty() {
        return (0, Vec::new());
    }

    let scores: Vec<f64> = pool
        .iter()
        .map(|cut| compute_cut_score(cut, &lp.obj, pre.obj_norm, pre.max_cut_nnz))
        .collect();

    let remaining_slots =
        (pre.orig_num_rows + env.cut_cfg.max_active_cuts).saturating_sub(lp.num_rows);
    let budget = env.cut_cfg.max_cuts_per_round.min(remaining_slots);
    if budget == 0 {
        return (0, Vec::new());
    }

    let selected = select_fair_orthogonal_cuts(&pool, &scores, budget, &mut pre.cos_work);
    if selected.is_empty() {
        return (0, Vec::new());
    }
    verify_cuts_paranoia(env, &selected, "root_cut_plane");

    let families: Vec<&'static str> = selected.iter().map(|c| c.family).collect();
    let batch: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = selected
        .into_iter()
        .map(|c| (c.cols, c.vals, f64::NEG_INFINITY, c.rhs))
        .collect();
    let added = lp.add_rows_batch(&batch);
    if added == 0 {
        return (0, Vec::new());
    }
    let mut fam_counts: Vec<(&'static str, usize)> = Vec::new();
    for fam in families.into_iter().take(added) {
        if let Some((_, cnt)) = fam_counts.iter_mut().find(|(f, _)| *f == fam) {
            *cnt += 1;
        } else {
            fam_counts.push((fam, 1));
        }
    }
    basis.extend_for_new_rows(lp.num_cols, added);
    (added, fam_counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::cmir::{AggPrecomp, find_next_aggregation_row};
    use crate::cuts::pool::DenseAcc;
    use crate::lp::solve_lp;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    fn bin_var(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn cont_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Continuous,
            lb,
            ub,
            obj,
        }
    }

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    fn test_cut_ctx<'a>(
        lp: &'a LpProblem,
        primal: &'a [f64],
        is_int: &'a [bool],
        is_bin: &'a [bool],
        row_is_int_slack: &'a [bool],
        vubs: &'a [Option<VubInfo>],
    ) -> CutContext<'a> {
        CutContext {
            lp,
            primal,
            is_int,
            is_bin,
            row_is_int_slack,
            vubs,
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 50,
        }
    }

    fn agg_choose(
        lp: &LpProblem,
        pre: &AggPrecomp,
        used: &[u32],
        allow_ineq: bool,
    ) -> Option<usize> {
        let primal = [1.0, 0.0, 0.0];
        let is_int = [false; 3];
        let row_int = vec![false; lp.num_rows];
        let vubs = [None; 3];
        let ctx = test_cut_ctx(lp, &primal, &is_int, &is_int, &row_int, &vubs);
        let mut base = DenseAcc::new(3);
        base.add(0, 1.0);
        find_next_aggregation_row(&ctx, pre, &base, used, 1, allow_ineq).map(|(r, _, _)| r)
    }

    #[test]
    fn aggregation_prefers_shortest_eligible_equality_then_column_order() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("x{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = [3, 2, 2]
            .into_iter()
            .enumerate()
            .map(|(r, len)| ConstraintRow {
                name: format!("r{r}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..len).map(ColIdx).collect(),
                vals: vec![1.0; len as usize],
            })
            .collect();
        let mip = MipProblem::new(
            "agg".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let pre = AggPrecomp {
            row_act: vec![1.0; 3],
            min_eq_len: vec![2, 2, 3],
            min_ineq_priority: vec![usize::MAX; 3],
            row_has_int: vec![false; 3],
            row_has_frac_int: vec![false; 3],
            row_active_cont: vec![1; 3],
        };
        assert_eq!(agg_choose(&lp, &pre, &[0, 0, 0], false), Some(1));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 0], false), Some(2));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 1], false), Some(0));
        assert_eq!(agg_choose(&lp, &pre, &[1, 1, 1], false), None);
    }

    #[test]
    fn aggregation_handles_inequality_only_and_mixed_priority_bounds() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("x{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "ineq2".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "eq3".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "ineq3".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "agg_mixed".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let pre = AggPrecomp {
            row_act: vec![1.0; 3],
            min_eq_len: vec![3, 3, 3],
            min_ineq_priority: vec![18, 18, 19],
            row_has_int: vec![false; 3],
            row_has_frac_int: vec![false; 3],
            row_active_cont: vec![1; 3],
        };
        assert_eq!(agg_choose(&lp, &pre, &[0, 0, 0], true), Some(1));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 0], true), Some(0));
        assert_eq!(agg_choose(&lp, &pre, &[1, 1, 0], true), Some(2));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 0], false), None);
    }

    #[test]
    fn aggregation_handles_inequality_only_priority_bounds() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("y{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "i3".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "i2".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "agg_ineq".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let pre = AggPrecomp {
            row_act: vec![1.0; 2],
            min_eq_len: vec![usize::MAX; 3],
            min_ineq_priority: vec![18, 18, 19],
            row_has_int: vec![false; 2],
            row_has_frac_int: vec![false; 2],
            row_active_cont: vec![1; 2],
        };
        assert_eq!(agg_choose(&lp, &pre, &[0, 0], false), None);
        assert_eq!(agg_choose(&lp, &pre, &[0, 0], true), Some(1));
    }

    #[test]
    fn gmi_cuts_tighten_fractional_root_lp_and_pass_paranoia() {
        let prob = MipProblem::new(
            "gmi_tiny".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
            ],
            vec![le_row("r0", &[0, 1, 2], &[2.0, 2.0, 2.0], 3.0)],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - (-1.5)).abs() < 1e-9);

        let mut basis = sol0.basis;
        let mut iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig::default();
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: Some(&dbg),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut iters,
            &mut telemetry,
        );
        assert!(added >= 1);
        assert!(
            telemetry
                .cuts_by_family
                .values()
                .map(|s| s.applied)
                .sum::<u64>()
                >= 1
        );
        assert!(
            telemetry
                .cuts_by_family
                .values()
                .map(|s| s.bound_gain)
                .sum::<f64>()
                >= 0.49
        );
        assert!(telemetry.lp.solves >= 1);

        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - (-1.0)).abs() < 1e-7);
    }

    #[test]
    fn vub_cmir_tightens_fixed_charge_relaxation_and_passes_paranoia() {
        let prob = MipProblem::new(
            "vub_cmir".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z0", 10.0),
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                cont_var("y0", 0.0, 4.0, 1.0),
                cont_var("y1", 0.0, 4.0, 1.0),
                cont_var("y2", 0.0, 4.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "demand".into(),
                    sense: RowSense::Ge,
                    lhs: 5.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                le_row("vub0", &[3, 0], &[1.0, -4.0], 0.0),
                le_row("vub1", &[4, 1], &[1.0, -4.0], 0.0),
                le_row("vub2", &[5, 2], &[1.0, -4.0], 0.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 0.0, 4.0, 1.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        let mut lp = LpProblem::from_mip(&pre.reduced, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 17.5).abs() < 1e-7);

        let mut basis = sol0.basis;
        let mut iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig::default();
        let env = CutEnv {
            reduced: &pre.reduced,
            map: &pre.map,
            debug_sol: Some(&dbg),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut iters,
            &mut telemetry,
        );
        assert!(added >= 1);
        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(sol1.obj_value >= 24.99, "got {}", sol1.obj_value);
    }

    #[test]
    fn knapsack_cover_and_zero_half_cuts_tighten_and_pass_paranoia() {
        let prob = MipProblem::new(
            "knap_zh".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
                bin_var("x3", -1.0),
            ],
            vec![le_row("k0", &[0, 1, 2, 3], &[3.0, 3.0, 3.0, 3.0], 5.0)],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0], 1e-6);
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert!((sol0.obj_value - (-5.0 / 3.0)).abs() < 1e-7);

        let is_bin = vec![true; lp.num_cols];
        let row_int = vec![true; lp.num_rows];
        let vubs = vec![None; lp.num_cols];
        let ctx = test_cut_ctx(&lp, &sol0.primal, &is_bin, &is_bin, &row_int, &vubs);
        let mut kc_pool = Vec::new();
        separate_knapsack_cover_cuts(&ctx, &mut kc_pool);
        assert!(!kc_pool.is_empty(), "expected lifted knapsack cover cut");
        for cut in &kc_pool {
            let orig_cols: Vec<ColIdx> = cut
                .cols
                .iter()
                .map(|&c| ColIdx(map.reduced_to_orig[c] as u32))
                .collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_knapsack_cover");
        }

        let odd_hole = MipProblem::new(
            "odd_hole".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
            ],
            vec![
                le_row("e01", &[0, 1], &[1.0, 1.0], 1.0),
                le_row("e12", &[1, 2], &[1.0, 1.0], 1.0),
                le_row("e02", &[0, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let dbg2 = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let lp2 = LpProblem::from_mip(&odd_hole, None, None);
        let sol2 = solve_lp(&lp2, &LpConfig::default());
        assert!((sol2.obj_value - (-1.5)).abs() < 1e-7);

        let is_int = vec![true; 3];
        let row_int2 = detect_integer_slack_rows(&lp2, &is_int);
        let vubs2 = vec![None; 3];
        let ctx2 = test_cut_ctx(&lp2, &sol2.primal, &is_int, &is_int, &row_int2, &vubs2);
        let mut zh_pool = Vec::new();
        separate_zero_half_cuts(&ctx2, &mut zh_pool);
        assert!(!zh_pool.is_empty(), "expected GF(2) zero-half odd-hole cut");
        for cut in &zh_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg2.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_zero_half");
        }
    }

    #[test]
    fn flow_cover_cuts_tighten_and_pass_paranoia() {
        let flow_prob = MipProblem::new(
            "flow_cover_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z0", 3.0),
                bin_var("z1", 3.0),
                cont_var("y0", 0.0, 4.0, -2.0),
                cont_var("y1", 0.0, 4.0, -2.0),
                cont_var("s", -0.5, 0.0, 0.0),
            ],
            vec![
                le_row("cap", &[2, 3, 4], &[1.0, 1.0, -1.0], 5.5),
                le_row("vub0", &[2, 0], &[1.0, -4.0], 0.0),
                le_row("vub1", &[3, 1], &[1.0, -4.0], 0.0),
            ],
        );
        let dbg_a = DebugSolution::new(vec![1.0, 1.0, 4.0, 1.5, 0.0], 1e-6);
        let dbg_b = DebugSolution::new(vec![1.0, 0.0, 4.0, 0.0, -0.5], 1e-6);
        let lp = LpProblem::from_mip(&flow_prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - (-6.875)).abs() < 1e-6);

        let is_int = vec![true, true, false, false, false];
        let row_int = vec![false; lp.num_rows];
        let vubs = detect_vubs(&flow_prob, &lp);
        let ctx = test_cut_ctx(&lp, &sol0.primal, &is_int, &is_int, &row_int, &vubs);
        let mut fc_pool = Vec::new();
        separate_flow_cover_cuts(&ctx, &mut fc_pool);
        assert!(!fc_pool.is_empty(), "expected violated flow-cover cut");
        for cut in &fc_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_a.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_flow_cover_a");
            dbg_b.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_flow_cover_b");
        }
    }

    #[test]
    fn flow_cover_aggregates_multi_period_linking_equalities_and_passes_paranoia() {
        // 3-period lot-sizing: each balance equality has only 1 VUB arc (y_t <= 4 z_t),
        // linked by inventory variables s1, s2 appearing with opposite signs (-1 and +1).
        // Single-row flow-cover cannot fire; 2..=3 row linking aggregation must separate cuts.
        let prob = MipProblem::new(
            "lotsize_3p".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                bin_var("z3", 10.0),
                cont_var("y1", 0.0, 4.0, 1.0),
                cont_var("y2", 0.0, 4.0, 1.0),
                cont_var("y3", 0.0, 4.0, 1.0),
                cont_var("s1", 0.0, 20.0, 0.5),
                cont_var("s2", 0.0, 20.0, 0.5),
            ],
            vec![
                ConstraintRow {
                    name: "bal1".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(3), ColIdx(6)],
                    vals: vec![1.0, -1.0],
                },
                ConstraintRow {
                    name: "bal2".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(6), ColIdx(4), ColIdx(7)],
                    vals: vec![1.0, 1.0, -1.0],
                },
                ConstraintRow {
                    name: "bal3".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(7), ColIdx(5)],
                    vals: vec![1.0, 1.0],
                },
                le_row("vub1", &[3, 0], &[1.0, -4.0], 0.0),
                le_row("vub2", &[4, 1], &[1.0, -4.0], 0.0),
                le_row("vub3", &[5, 2], &[1.0, -4.0], 0.0),
            ],
        );
        // Valid integer solutions: (z1=1,z2=1,z3=1, y1=3,y2=3,y3=3, s1=0,s2=0)
        // and (z1=1,z2=1,z3=1, y1=4,y2=4,y3=1, s1=1,s2=2).
        let dbg_a = DebugSolution::new(vec![1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 0.0, 0.0], 1e-6);
        let dbg_b = DebugSolution::new(vec![1.0, 1.0, 1.0, 4.0, 4.0, 1.0, 1.0, 2.0], 1e-6);

        let lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 31.5).abs() < 1e-6);

        let is_int = vec![true, true, true, false, false, false, false, false];
        let row_int = vec![false; lp.num_rows];
        let vubs = detect_vubs(&prob, &lp);
        let ctx = test_cut_ctx(&lp, &sol0.primal, &is_int, &is_int, &row_int, &vubs);
        let mut fc_pool = Vec::new();
        separate_flow_cover_cuts(&ctx, &mut fc_pool);
        assert!(
            !fc_pool.is_empty(),
            "expected aggregated multi-period flow-cover cuts"
        );
        for cut in &fc_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_a.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_mp_fc_a");
            dbg_b.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_mp_fc_b");
        }
    }

    #[test]
    fn cut_scoring_prefers_sparse_and_objective_aligned_cuts() {
        let obj = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let obj_norm = 1.0;
        let aligned_sparse = Cut {
            cols: vec![0],
            vals: vec![1.0],
            rhs: 1.0,
            efficacy: 0.5,
            norm: 1.0,
            family: "cmir",
        };
        let orth_sparse = Cut {
            cols: vec![1],
            vals: vec![1.0],
            rhs: 1.0,
            efficacy: 0.5,
            norm: 1.0,
            family: "cmir",
        };
        let orth_dense = Cut {
            cols: vec![1, 2, 3, 4, 5],
            vals: vec![1.0; 5],
            rhs: 1.0,
            efficacy: 0.5,
            norm: 5.0_f64.sqrt(),
            family: "cmir",
        };
        let s_aligned = compute_cut_score(&aligned_sparse, &obj, obj_norm, 10);
        let s_orth = compute_cut_score(&orth_sparse, &obj, obj_norm, 10);
        let s_dense = compute_cut_score(&orth_dense, &obj, obj_norm, 10);
        assert!(s_aligned > s_orth, "{s_aligned} <= {s_orth}");
        assert!(s_orth > s_dense, "{s_orth} <= {s_dense}");
    }

    #[test]
    fn fair_selection_reserves_per_family_quotas_against_flooding() {
        let mut pool = Vec::new();
        let mut scores = Vec::new();
        // Flood 20 orthogonal cmir cuts with high score 2.0
        for j in 0..20 {
            pool.push(Cut {
                cols: vec![j],
                vals: vec![1.0],
                rhs: 1.0,
                efficacy: 2.0,
                norm: 1.0,
                family: Component::Cmir.as_str(),
            });
            scores.push(2.0);
        }
        // Add 3 flow_cover and 3 gmi cuts with lower score 0.8 on distinct coordinates
        for j in 20..23 {
            pool.push(Cut {
                cols: vec![j],
                vals: vec![1.0],
                rhs: 1.0,
                efficacy: 0.8,
                norm: 1.0,
                family: Component::FlowCover.as_str(),
            });
            scores.push(0.8);
        }
        for j in 23..26 {
            pool.push(Cut {
                cols: vec![j],
                vals: vec![1.0],
                rhs: 1.0,
                efficacy: 0.7,
                norm: 1.0,
                family: Component::Gmi.as_str(),
            });
            scores.push(0.7);
        }

        let mut cos_work = vec![0.0_f64; 30];
        let selected = select_fair_orthogonal_cuts(&pool, &scores, 12, &mut cos_work);
        assert_eq!(selected.len(), 12);
        let fc_cnt = selected
            .iter()
            .filter(|c| c.family == Component::FlowCover.as_str())
            .count();
        let gmi_cnt = selected
            .iter()
            .filter(|c| c.family == Component::Gmi.as_str())
            .count();
        assert!(fc_cnt >= 2, "expected flow_cover quota, got {fc_cnt}");
        assert!(gmi_cnt >= 2, "expected gmi quota, got {gmi_cnt}");
    }

    #[test]
    fn cut_aging_keeps_one_round_inactive_and_purges_persistently_inactive() {
        let prob = MipProblem::new(
            "aging".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![cont_var("x0", 0.0, 10.0, 1.0)],
            vec![le_row("r0", &[0], &[-1.0], -1.0)],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        let mut basis = sol0.basis;
        let orig_m = lp.num_rows;

        // Add one loose (inactive) cut: x0 <= 5.0
        lp.add_row(&[0], &[1.0], f64::NEG_INFINITY, 5.0);
        basis.extend_for_new_rows(lp.num_cols, 1);
        let mut cut_age = vec![0u16; 1];

        // Round 1 inactive -> age becomes 1 -> NOT purged at MAX_CUT_INACTIVE_AGE (2)
        update_cut_ages(&lp, &basis, orig_m, &mut cut_age);
        assert_eq!(cut_age, vec![1]);
        assert_eq!(
            purge_aged_cuts(
                &mut lp,
                &mut basis,
                orig_m,
                Some(&mut cut_age),
                MAX_CUT_INACTIVE_AGE
            ),
            0
        );
        assert_eq!(lp.num_rows, orig_m + 1);

        // Round 2 inactive -> age becomes 2 -> purged cleanly!
        update_cut_ages(&lp, &basis, orig_m, &mut cut_age);
        assert_eq!(cut_age, vec![2]);
        assert_eq!(
            purge_aged_cuts(
                &mut lp,
                &mut basis,
                orig_m,
                Some(&mut cut_age),
                MAX_CUT_INACTIVE_AGE
            ),
            1
        );
        assert_eq!(lp.num_rows, orig_m);
        assert_eq!(cut_age, Vec::<u16>::new());
        assert_eq!(basis.basic_vars.len(), orig_m);
    }

    #[test]
    fn stalled_round_continuation_extends_only_while_fractionality_improves() {
        let prob = MipProblem::new(
            "stall".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 1.0), bin_var("x1", 1.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();

        // Case A: no fractionality improvement and no vertex movement -> stops at 2 stalled rounds.
        let mut st_a = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1);
        assert!(st_a.should_continue_after_optimal(1.0, 0.0, 10, &is_int, &budget, 1.5));
        assert!(!st_a.should_continue_after_optimal(1.0, 0.0, 10, &is_int, &budget, 1.5));

        // Case B: fractionality improves every round -> continues past 2 and caps at 8.
        let mut st_b = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1);
        for step in 1..=7 {
            st_b.cur_primal = vec![0.5 - 0.05 * f64::from(step), 0.5];
            assert!(
                st_b.should_continue_after_optimal(1.0, 0.05, 100, &is_int, &budget, 1.5),
                "expected continuation at stalled round {step}"
            );
        }
        st_b.cur_primal = vec![0.1, 0.5];
        assert!(!st_b.should_continue_after_optimal(1.0, 0.05, 100, &is_int, &budget, 1.5));
    }

    #[test]
    fn interrupted_cut_round_reverts_appended_cuts_and_preserves_basis() {
        let prob = MipProblem::new(
            "revert_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z0", 10.0),
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                cont_var("y0", 0.0, 4.0, 1.0),
                cont_var("y1", 0.0, 4.0, 1.0),
                cont_var("y2", 0.0, 4.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "demand".into(),
                    sense: RowSense::Ge,
                    lhs: 5.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                le_row("vub0", &[3, 0], &[1.0, -4.0], 0.0),
                le_row("vub1", &[4, 1], &[1.0, -4.0], 0.0),
                le_row("vub2", &[5, 2], &[1.0, -4.0], 0.0),
            ],
        );
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        let orig_rows = lp.num_rows;
        let orig_basic_vars = sol0.basis.basic_vars.clone();
        let orig_var_status = sol0.basis.var_status.clone();

        // Force LP reoptimization to hit IterationLimit (1 iter) on round 0.
        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig {
            budget: Budget::deterministic(None, Some(1)),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut telemetry,
        );
        // Either round 0 completed in 1 iter (valid) or hit IterationLimit and reverted cleanly.
        if added == 0 {
            assert_eq!(lp.num_rows, orig_rows);
            assert_eq!(basis.basic_vars, orig_basic_vars);
            assert_eq!(basis.var_status, orig_var_status);
        }
        // Regardless, lp and basis must remain completely consistent and re-solvable.
        assert_eq!(basis.basic_vars.len(), lp.num_rows);
        assert_eq!(basis.var_status.len(), lp.num_cols + lp.num_rows);
        let verify_sol = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(verify_sol.status, LpStatus::Optimal);

        // Also test revert_appended_rows directly on a multi-cut batch.
        let prev_rows = lp.num_rows;
        let prev_basic = basis.basic_vars.clone();
        let prev_status = basis.var_status.clone();
        let prev_infeas = lp.trivially_infeasible;
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 1.0);
        lp.add_row(&[1, 2], &[1.0, 1.0], f64::NEG_INFINITY, 1.0);
        basis.extend_for_new_rows(lp.num_cols, 2);
        assert_eq!(lp.num_rows, prev_rows + 2);

        revert_appended_rows(&mut lp, &mut basis, prev_rows, prev_infeas);
        assert_eq!(lp.num_rows, prev_rows);
        assert_eq!(basis.basic_vars, prev_basic);
        assert_eq!(basis.var_status, prev_status);
        let verify_after_revert = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(verify_after_revert.status, LpStatus::Optimal);
    }

    #[test]
    fn multirow_cmir_eliminates_continuous_vars_and_passes_paranoia() {
        // 3-row mixed-integer network capacity problem:
        //   Row 0 (Eq, pure cont):   y1 + y2 = 5
        //   Row 1 (Le, mixed, 3var): y1 - 4 z1 - 4 z2 <= 0
        //   Row 2 (Le, mixed, 3var): y2 - 4 z3 - 4 z4 <= 0
        // No 2-var VUBs exist and every individual row has either 0 integers or RHS 0,
        // so single-row c-MIR finds NO cut. Eliminating y1 and y2 across all 3 rows yields
        // -4(z1+z2+z3+z4) <= -5 -> z1+z2+z3+z4 >= 2, closing LP bound 12.5 -> 20.0.
        let prob = MipProblem::new(
            "multirow_cmir_3row".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                bin_var("z3", 10.0),
                bin_var("z4", 10.0),
                cont_var("y1", 0.0, f64::INFINITY, 0.0),
                cont_var("y2", 0.0, f64::INFINITY, 0.0),
            ],
            vec![
                ConstraintRow {
                    name: "flow_bal".into(),
                    sense: RowSense::Eq,
                    lhs: 5.0,
                    rhs: 5.0,
                    cols: vec![ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0],
                },
                le_row("cap1", &[4, 0, 1], &[1.0, -4.0, -4.0], 0.0),
                le_row("cap2", &[5, 2, 3], &[1.0, -4.0, -4.0], 0.0),
            ],
        );
        let dbg_opt_a = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0, 4.0, 1.0], 1e-6);
        let dbg_opt_b = DebugSolution::new(vec![1.0, 1.0, 0.0, 0.0, 5.0, 0.0], 1e-6);
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };

        let mut lp = LpProblem::from_mip(&prob, None, None);
        let is_int = vec![true, true, true, true, false, false];
        let row_int = vec![false; lp.num_rows];
        let vubs = detect_vubs(&prob, &lp);
        assert!(vubs.iter().all(Option::is_none));

        // Direct separator test at interior fractional LP optimum y1=2.5, y2=2.5.
        let frac_primal = vec![0.625, 0.0, 0.625, 0.0, 2.5, 2.5];
        let ctx = test_cut_ctx(&lp, &frac_primal, &is_int, &is_int, &row_int, &vubs);
        let mut cmir_pool = Vec::new();
        separate_cmir_cuts(&ctx, &mut cmir_pool);
        assert!(
            !cmir_pool.is_empty(),
            "expected violated 3-row continuous-elimination c-MIR cut"
        );
        for cut in &cmir_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_opt_a.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_3row_cmir_a");
            dbg_opt_b.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_3row_cmir_b");
        }

        // End-to-end root cut loop with ONLY c-MIR enabled closes LP 12.5 -> 20.0.
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 12.5).abs() < 1e-7);

        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let toggles_res =
            SolverToggles::from_disable_csv("gmi,flow_cover,knapsack_cover,zero_half");
        assert!(toggles_res.is_ok());
        let toggles = toggles_res.unwrap_or_default();
        let cfg = CutConfig {
            toggles,
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: Some(&dbg_opt_a),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut telemetry,
        );
        assert!(added >= 1);
        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(
            sol1.obj_value >= 19.99,
            "expected c-MIR multi-row bound >= 20.0, got {}",
            sol1.obj_value
        );
    }

    fn assert_cut_valid_exhaustive(weights: &[f64], cap: f64, cut: &Cut) {
        let n = weights.len();
        for mask in 0u32..(1u32 << n) {
            let x: Vec<f64> = (0..n).map(|j| f64::from((mask >> j) & 1)).collect();
            let knap_lhs: f64 = weights.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            if knap_lhs <= cap + 1e-9 {
                let cut_lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| v * x[c])
                    .sum();
                assert!(
                    cut_lhs <= cut.rhs + 1e-7,
                    "invalid lifted cover cut at x={x:?}: {cut_lhs} > {}",
                    cut.rhs
                );
            }
        }
    }

    #[test]
    fn exact_lifted_knapsack_cover_up_lifting_passes_exhaustive_and_paranoia() {
        // Exact sequential up-lifting on 10 x0 + 6 x1 + 6 x2 + 6 x3 <= 15.
        // Minimal cover C = {1,2,3} (rhs=2); exact up-lifting assigns alpha_0 = 2 > 1.
        let weights = [10.0, 6.0, 6.0, 6.0];
        let cap = 15.0;
        let prob_up = MipProblem::new(
            "knap_uplift".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
                bin_var("x3", -1.0),
            ],
            vec![le_row("k_up", &[0, 1, 2, 3], &weights, cap)],
        );
        let lp_up = LpProblem::from_mip(&prob_up, None, None);
        let primal_up = vec![0.2, 0.8, 0.8, 0.566_666_666_7];
        let is_bin4 = vec![true; 4];
        let row_int1 = vec![true];
        let vubs4 = vec![None; 4];
        let ctx_up = test_cut_ctx(&lp_up, &primal_up, &is_bin4, &is_bin4, &row_int1, &vubs4);
        let mut up_cuts = Vec::new();
        separate_knapsack_cover_cuts(&ctx_up, &mut up_cuts);
        assert!(!up_cuts.is_empty(), "expected up-lifted knapsack cover cut");

        let dbg_opt = DebugSolution::new(vec![0.0, 1.0, 1.0, 0.0], 1e-6);
        let mut saw_strong_uplift = false;
        for cut in &up_cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_opt.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_uplift_paranoia");
            let mut coeff = [0.0_f64; 4];
            for (&c, &v) in cut.cols.iter().zip(cut.vals.iter()) {
                coeff[c] = v;
            }
            if coeff[0] > 1.5 * coeff[1].max(1e-9) {
                saw_strong_uplift = true;
            }
            assert_cut_valid_exhaustive(&weights, cap, cut);
        }
        assert!(
            saw_strong_uplift,
            "expected strictly stronger up-lifting coefficient alpha_0 = 2 on x0"
        );
    }

    #[test]
    fn exact_lifted_knapsack_cover_down_lifting_passes_exhaustive_and_paranoia() {
        // Exact sequential down-lifting (x0 = 1 in LP) + non-integer weights:
        //   30.3 x0 + 10.1 x1 + 10.1 x2 + 10.1 x3 + 25.2 x4 <= 55.5
        // Fixing x0 = 1 gives b' = 25.2, C' = {1,2,3}, up-lifts x4 with alpha_4 = 2,
        // and down-lifts x0 with gamma_0 = 3 -> facet 3 x0 + x1 + x2 + x3 + 2 x4 <= 5.
        let weights = [30.3, 10.1, 10.1, 10.1, 25.2];
        let cap = 55.5;
        let prob_dn = MipProblem::new(
            "knap_downlift".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
                bin_var("x3", -1.0),
                bin_var("x4", -1.0),
            ],
            vec![le_row("k_dn", &[0, 1, 2, 3, 4], &weights, cap)],
        );
        let lp_dn = LpProblem::from_mip(&prob_dn, None, None);
        let primal_dn = vec![1.0, 0.85, 0.85, 0.65, 0.05];
        let is_bin5 = vec![true; 5];
        let row_int1 = vec![true];
        let vubs5 = vec![None; 5];
        let ctx_dn = test_cut_ctx(&lp_dn, &primal_dn, &is_bin5, &is_bin5, &row_int1, &vubs5);
        let mut dn_cuts = Vec::new();
        separate_knapsack_cover_cuts(&ctx_dn, &mut dn_cuts);
        assert!(
            !dn_cuts.is_empty(),
            "expected down-lifted knapsack cover cut"
        );

        let dbg_feasa = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let dbg_feasb = DebugSolution::new(vec![0.0, 1.0, 1.0, 1.0, 1.0], 1e-6);
        let mut saw_downlift_facet = false;
        for cut in &dn_cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_feasa.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_downlift_a");
            dbg_feasb.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_downlift_b");
            let mut coeff = [0.0_f64; 5];
            for (&c, &v) in cut.cols.iter().zip(cut.vals.iter()) {
                coeff[c] = v;
            }
            if coeff[4] > 1.5 * coeff[1].max(1e-9) && coeff[0] > 2.5 * coeff[1].max(1e-9) {
                saw_downlift_facet = true;
            }
            assert_cut_valid_exhaustive(&weights, cap, cut);
        }
        assert!(
            saw_downlift_facet,
            "expected down-lifted facet 3 x0 + x1 + x2 + x3 + 2 x4 <= 5"
        );
    }

    #[test]
    fn clique_separator_finds_triangle_packing_and_passes_paranoia() {
        // Odd-cycle / triangle packing relaxation:
        //   min -x0 - x1 - x2 s.t. x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1.
        // LP optimum is (0.5, 0.5, 0.5) with obj = -1.5; exact 3-clique x0 + x1 + x2 <= 1
        // tightens LP to exact integer optimum -1.0.
        let prob = MipProblem::new(
            "triangle_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
            ],
            vec![
                le_row("e01", &[0, 1], &[1.0, 1.0], 1.0),
                le_row("e12", &[1, 2], &[1.0, 1.0], 1.0),
                le_row("e02", &[0, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_bin = vec![true; 3];
        let row_int = vec![true; 3];
        let vubs = vec![None; 3];
        let primal = vec![0.5, 0.5, 0.5];
        let graph = CliqueGraph::build(&lp, &is_bin, lp.num_rows);
        let ctx = test_cut_ctx(&lp, &primal, &is_bin, &is_bin, &row_int, &vubs);
        let mut cuts = Vec::new();
        separate_clique_cuts(&ctx, &graph, &mut cuts);
        assert!(!cuts.is_empty(), "expected violated 3-clique cut");

        let dbg_sols = [
            DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6),
            DebugSolution::new(vec![0.0, 1.0, 0.0], 1e-6),
            DebugSolution::new(vec![0.0, 0.0, 1.0], 1e-6),
        ];
        for cut in &cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            for dbg in &dbg_sols {
                dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_clique_triangle");
            }
            assert_eq!(cut.cols.len(), 3, "expected full 3-clique support");
        }

        // Also test complemented binary literals: x0 <= x1, x2 <= x1, x0 + x2 <= 1.
        // Clique {x0, 1 - x1, x2} yields x0 - x1 + x2 <= 0, violated at (0.5, 0.5, 0.5).
        let prob_comp = MipProblem::new(
            "comp_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", -1.0), bin_var("x1", 1.0), bin_var("x2", -1.0)],
            vec![
                le_row("imp0", &[0, 1], &[1.0, -1.0], 0.0),
                le_row("imp2", &[2, 1], &[1.0, -1.0], 0.0),
                le_row("pack02", &[0, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let lp_c = LpProblem::from_mip(&prob_comp, None, None);
        let graph_c = CliqueGraph::build(&lp_c, &is_bin, lp_c.num_rows);
        let ctx_c = test_cut_ctx(&lp_c, &primal, &is_bin, &is_bin, &row_int, &vubs);
        let mut comp_cuts = Vec::new();
        separate_clique_cuts(&ctx_c, &graph_c, &mut comp_cuts);
        assert!(
            !comp_cuts.is_empty(),
            "expected violated complemented 3-clique cut"
        );
        let dbg_comp = [
            DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6),
            DebugSolution::new(vec![1.0, 1.0, 0.0], 1e-6),
            DebugSolution::new(vec![0.0, 1.0, 1.0], 1e-6),
        ];
        for cut in &comp_cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            for dbg in &dbg_comp {
                dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_clique_comp");
            }
        }
    }

    #[test]
    fn implied_bound_separator_finds_vub_vlb_and_strengthening_with_paranoia() {
        // Direct VUB (from 2-var row with tighter col_ub):
        //   x0 in [0, 80], z in {0, 1}, row: x0 + 100 z <= 150.
        //   When z = 1 => x0 <= 50; direct implied-bound cut: x0 + 30 z <= 80.
        //   At (x0=80, z=0.5): row 80 + 50 = 130 <= 150, cut 80 + 15 = 95 > 80.
        // Direct VLB:
        //   x1 in [0, 100], row: -x1 + 40 z <= 10 (i.e. x1 >= 40 z - 10).
        //   When z = 1 => x1 >= 30; direct VLB cut: -x1 + 30 z <= 0.
        //   At (x1=10, z=0.5): row -10 + 20 = 10 <= 10, cut -10 + 15 = 5 > 0.
        // 1-row implied-bound strengthening:
        //   x2, x3 in [0, 6], x2 - 4 z <= 2, x3 - 4 z <= 2, and x2 + x3 <= 10.
        //   When z = 0 => x2 <= 2, x3 <= 2 => M_0 = 4 < 10 => x2 + x3 - 6 z <= 4.
        //   At (z=0.5, x2=4, x3=4): base row 8 <= 10, strengthened cut 8 - 3 = 5 > 4.
        let prob = MipProblem::new(
            "ib_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z", 0.0),
                cont_var("x0", 0.0, 80.0, -1.0),
                cont_var("x1", 0.0, 100.0, 1.0),
                cont_var("x2", 0.0, 6.0, -1.0),
                cont_var("x3", 0.0, 6.0, -1.0),
            ],
            vec![
                le_row("r_vub", &[1, 0], &[1.0, 100.0], 150.0),
                le_row("r_vlb", &[2, 0], &[-1.0, 40.0], 10.0),
                le_row("r_u2", &[3, 0], &[1.0, -4.0], 2.0),
                le_row("r_u3", &[4, 0], &[1.0, -4.0], 2.0),
                le_row("r_sum", &[3, 4], &[1.0, 1.0], 10.0),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = vec![true, false, false, false, false];
        let row_int = vec![false; 5];
        let vubs = vec![None; 5];
        let primal = vec![0.5, 80.0, 10.0, 4.0, 4.0];
        let table = ImpliedBoundTable::build(&lp, &is_int, lp.num_rows);
        let ctx = test_cut_ctx(&lp, &primal, &is_int, &is_int, &row_int, &vubs);
        let mut cuts = Vec::new();
        separate_implied_bound_cuts(&ctx, &table, &mut cuts);
        assert!(
            cuts.len() >= 3,
            "expected direct VUB, direct VLB, and 1-row strengthened cuts, got {}",
            cuts.len()
        );

        let dbg_z0 = DebugSolution::new(vec![0.0, 80.0, 0.0, 2.0, 2.0], 1e-6);
        let dbg_z1 = DebugSolution::new(vec![1.0, 50.0, 30.0, 5.0, 5.0], 1e-6);
        let mut saw_vub = false;
        let mut saw_vlb = false;
        let mut saw_strengthen = false;
        for cut in &cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_z0.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_ib_z0");
            dbg_z1.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_ib_z1");
            if cut.cols.contains(&1) && cut.cols.contains(&0) {
                saw_vub = true;
            }
            if cut.cols.contains(&2) && cut.cols.contains(&0) {
                saw_vlb = true;
            }
            if cut.cols.contains(&3) && cut.cols.contains(&4) && cut.cols.contains(&0) {
                saw_strengthen = true;
            }
        }
        assert!(saw_vub, "expected direct VUB implied-bound cut");
        assert!(saw_vlb, "expected direct VLB implied-bound cut");
        assert!(
            saw_strengthen,
            "expected 1-row strengthened implied-bound cut"
        );
    }

    #[test]
    fn degenerate_root_vertex_movement_continues_past_two_zero_gain_rounds_within_caps() {
        let prob = MipProblem::new(
            "degen_stall".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 1.0), bin_var("x1", 1.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();

        // Constant fractionality (total_frac stays 1.0) and zero objective gain,
        // but primal vertex moves meaningfully (> 1e-4) each round -> continues up to 8 stalled rounds.
        let mut st = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1);
        for round in 1..=7 {
            let move_amt = 0.02;
            assert!(
                st.should_continue_after_optimal(1.0, move_amt, 50, &is_int, &budget, 1.5),
                "expected vertex-movement continuation at zero-gain round {round}"
            );
        }
        // Round 8 hits MAX_STALL_ROUNDS_DEGEN = 8.
        assert!(!st.should_continue_after_optimal(1.0, 0.02, 50, &is_int, &budget, 1.5));

        // Deterministic LP-iteration cap stops after 2 stalled rounds when stall_lp_iters > MAX_STALL_LP_ITERS.
        let mut st_cap = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1);
        assert!(st_cap.should_continue_after_optimal(
            1.0,
            0.05,
            MAX_STALL_LP_ITERS,
            &is_int,
            &budget,
            1.5
        ));
        assert!(!st_cap.should_continue_after_optimal(1.0, 0.05, 1, &is_int, &budget, 1.5));
    }
}
