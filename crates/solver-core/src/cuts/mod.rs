//! Sound root cutting-plane separators (GMI, VUB-substituted c-MIR, flow-cover,
//! knapsack-cover, and zero-half) with fast O(nnz) orthogonality filtering and inactive-cut purging.
//!
//! Every generated cut is:
//! 1. Derived in unscaled original-reduced space with exact safe rounding/drop relaxation.
//! 2. Filtered for numerical conditioning (coefficient dynamic range, sparsity, efficacy, orthogonality).
//! 3. Verified live against `DebugSolution` under `--features paranoia` before being added.

mod cmir;
mod cover;
mod flow_cover;
mod gmi;
mod pool;
mod zero_half;

use crate::budget::{Budget, Timer};
use crate::cuts::cmir::separate_cmir_cuts;
use crate::cuts::cover::separate_knapsack_cover_cuts;
use crate::cuts::flow_cover::separate_flow_cover_cuts;
use crate::cuts::gmi::separate_gmi_cuts;
use crate::cuts::pool::{
    CutContext, detect_integer_slack_rows, detect_vubs, eval_min_obj, select_orthogonal_cuts,
};
use crate::cuts::zero_half::separate_zero_half_cuts;
use crate::index::ColIdx;
use crate::lp::{Basis, LpConfig, LpProblem, LpStatus, VarStatus, csr_to_csc, solve_lp_with_basis};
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
    is_int: Vec<bool>,
    is_bin: Vec<bool>,
    row_is_int_slack: Vec<bool>,
    vubs: Vec<Option<VubInfo>>,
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
        Some(Self {
            orig_num_rows,
            max_cut_nnz: (lp.num_cols / 3).clamp(60, 180),
            row_is_int_slack: detect_integer_slack_rows(lp, &is_int),
            vubs: detect_vubs(reduced, lp),
            is_int,
            is_bin,
            cos_work: vec![0.0_f64; lp.num_cols],
        })
    }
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
        purge_inactive_cuts(lp, basis, orig_num_rows);
    }
    let Some(mut pre) = RootCutPrecomp::build(env.reduced, lp, orig_num_rows) else {
        return 0;
    };

    let mut cur_primal = initial_primal.to_vec();
    let mut prev_obj = eval_min_obj(lp, &cur_primal);
    let mut total_applied = 0usize;
    let mut stall_rounds = 0usize;

    for round in 0..env.cut_cfg.max_rounds {
        if round_budget.is_time_exceeded() || round_budget.lp_iters_exceeded(*lp_iters) {
            break;
        }
        if lp.num_rows > orig_num_rows + 220 {
            purge_inactive_cuts(lp, basis, orig_num_rows);
        }
        if lp.num_rows >= orig_num_rows + env.cut_cfg.max_active_cuts {
            break;
        }

        let (added, round_families) = separate_and_apply_round(
            env,
            &mut pre,
            lp,
            basis,
            &cur_primal,
            &round_budget,
            telemetry,
        );
        if added == 0 {
            break;
        }
        total_applied += added;

        let max_lp_iters = round_budget.remaining_lp_iters(*lp_iters, 15_000) as u64;
        if max_lp_iters == 0 {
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
                *basis = sol.basis;
                cur_primal = sol.primal;
                let new_obj = eval_min_obj(lp, &cur_primal);
                let gain = new_obj - prev_obj;
                if gain > 0.0 {
                    let denom = added as f64;
                    for (fam, cnt) in &round_families {
                        telemetry.record_cut_bound_gain(fam, gain * (*cnt as f64) / denom);
                    }
                }
                let rel_gain = gain / (1.0 + prev_obj.abs());
                prev_obj = new_obj;

                if (0..n).all(|j| {
                    !pre.is_int[j] || (cur_primal[j] - cur_primal[j].round()).abs() <= 1e-6
                }) {
                    break;
                }
                if rel_gain < 1e-5 && gain < 1e-5 {
                    stall_rounds += 1;
                    if stall_rounds >= 2 {
                        break;
                    }
                } else {
                    stall_rounds = 0;
                }
            }
            LpStatus::Infeasible | LpStatus::DualCutoff => return total_applied,
            _ => break,
        }
    }

    if lp.num_rows > orig_num_rows {
        purge_inactive_cuts(lp, basis, orig_num_rows);
    }
    total_applied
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
    let mut run_family = |pool: &mut Vec<Cut>,
                          comp: Component,
                          label: &'static str,
                          sep: &mut dyn FnMut(&mut Vec<Cut>)| {
        if !env.cut_cfg.toggles.is_enabled(comp) {
            return;
        }
        let t = Timer::start();
        let mark = pool.len();
        sep(pool);
        for c in &mut pool[mark..] {
            c.family = comp.as_str();
        }
        verify_cuts_paranoia(env, &pool[mark..], label);
        telemetry.record_cut_generated(comp.as_str(), (pool.len() - mark) as u64, t.elapsed_s());
    };

    run_family(&mut pool, Component::Cmir, "root_cut_cmir", &mut |p| {
        separate_cmir_cuts(&ctx, p);
    });
    if pool.len() < 40 {
        run_family(
            &mut pool,
            Component::FlowCover,
            "root_cut_flow_cover",
            &mut |p| separate_flow_cover_cuts(&ctx, p),
        );
    }
    run_family(
        &mut pool,
        Component::KnapsackCover,
        "root_cut_knapsack_cover",
        &mut |p| separate_knapsack_cover_cuts(&ctx, p),
    );
    run_family(
        &mut pool,
        Component::ZeroHalf,
        "root_cut_zero_half",
        &mut |p| separate_zero_half_cuts(&ctx, p),
    );
    if round_budget.elapsed_fraction(env.cut_cfg.time_budget_s) < 0.85 {
        run_family(&mut pool, Component::Gmi, "root_cut_gmi", &mut |p| {
            separate_gmi_cuts(&ctx, basis, p);
        });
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
    let mut pool = separate_cut_pool(env, pre, lp, basis, cur_primal, round_budget, telemetry);
    if pool.is_empty() {
        return (0, Vec::new());
    }

    pool.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
            .then_with(|| a.rhs.total_cmp(&b.rhs))
    });

    let remaining_slots =
        (pre.orig_num_rows + env.cut_cfg.max_active_cuts).saturating_sub(lp.num_rows);
    let budget = env.cut_cfg.max_cuts_per_round.min(remaining_slots);
    if budget == 0 {
        return (0, Vec::new());
    }

    let selected = select_orthogonal_cuts(&pool, budget, &mut pre.cos_work);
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
        telemetry.record_cut_applied(fam);
        if let Some((_, cnt)) = fam_counts.iter_mut().find(|(f, _)| *f == fam) {
            *cnt += 1;
        } else {
            fam_counts.push((fam, 1));
        }
    }
    basis.extend_for_new_rows(lp.num_cols, added);
    (added, fam_counts)
}

/// Removes added cut rows (`r >= orig_num_rows`) whose logical slack is `Basic` at the current
/// optimal LP basis.
fn purge_inactive_cuts(lp: &mut LpProblem, basis: &mut Basis, orig_num_rows: usize) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if m <= orig_num_rows || basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }

    let mut keep_row = vec![true; m];
    let mut dropped = 0usize;
    for r in orig_num_rows..m {
        if matches!(basis.var_status[n + r], VarStatus::Basic(_)) {
            keep_row[r] = false;
            dropped += 1;
        }
    }
    if dropped == 0 {
        return;
    }

    let mut old_to_new: Vec<Option<usize>> = vec![None; m];
    let mut new_m = 0usize;
    for r in 0..m {
        if keep_row[r] {
            old_to_new[r] = Some(new_m);
            new_m += 1;
        }
    }

    let mut new_lhs = Vec::with_capacity(new_m);
    let mut new_rhs = Vec::with_capacity(new_m);
    let mut new_orig_map = Vec::with_capacity(new_m);
    let mut new_row_starts = Vec::with_capacity(new_m + 1);
    let mut new_row_cols = Vec::with_capacity(lp.row_cols.len());
    let mut new_row_vals = Vec::with_capacity(lp.row_vals.len());
    new_row_starts.push(0);

    for r in 0..m {
        if !keep_row[r] {
            continue;
        }
        new_lhs.push(lp.row_lhs[r]);
        new_rhs.push(lp.row_rhs[r]);
        new_orig_map.push(lp.orig_row_map[r]);
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        new_row_cols.extend_from_slice(&lp.row_cols[start..end]);
        new_row_vals.extend_from_slice(&lp.row_vals[start..end]);
        new_row_starts.push(new_row_cols.len());
    }

    let (col_starts, col_rows, col_vals) =
        csr_to_csc(new_m, n, &new_row_starts, &new_row_cols, &new_row_vals);

    lp.num_rows = new_m;
    lp.row_lhs = new_lhs;
    lp.row_rhs = new_rhs;
    lp.orig_row_map = new_orig_map;
    lp.row_starts = new_row_starts;
    lp.row_cols = new_row_cols;
    lp.row_vals = new_row_vals;
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;

    let mut new_basic_vars = Vec::with_capacity(new_m);
    let mut new_var_status = vec![VarStatus::AtLower; n + new_m];
    new_var_status[..n].copy_from_slice(&basis.var_status[..n]);
    for r in 0..m {
        if let Some(nr) = old_to_new[r] {
            new_var_status[n + nr] = basis.var_status[n + r];
        }
    }

    let mut new_dse = Vec::with_capacity(new_m);
    let old_dse = basis.dse_weights.as_deref();
    for (pos, &v) in basis.basic_vars.iter().enumerate() {
        let remapped = if v < n {
            Some(v)
        } else {
            old_to_new[v - n].map(|nr| n + nr)
        };
        if let Some(new_v) = remapped {
            let new_pos = new_basic_vars.len();
            new_basic_vars.push(new_v);
            new_var_status[new_v] = VarStatus::Basic(new_pos);
            new_dse.push(old_dse.and_then(|d| d.get(pos).copied()).unwrap_or(1.0));
        }
    }

    basis.basic_vars = new_basic_vars;
    basis.var_status = new_var_status;
    basis.dse_weights = Some(new_dse);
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
}
