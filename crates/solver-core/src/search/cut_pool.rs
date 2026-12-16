//! Global cut pool with deterministic aging, LP deactivation, and shallow-node reactivation.
//!
//! Stores ONLY globally valid linear cuts `a^T x <= rhs` originating from root cuts or
//! depth-0 globally valid cuts — NEVER local child cuts derived under branched bounds.

use crate::budget::Timer;
use crate::index::ColIdx;
use crate::lp::{LpConfig, LpProblem, LpSolution, LpStatus, csr_to_csc, solve_lp_with_basis};
use crate::paranoia::DebugSolution;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::node::{build_node_lp_config, node_safe_dual};
use crate::search::node_cuts::try_admit_local_cut_primal;
use crate::search::types::{SearchNode, gap_closed};
use crate::search::{TreeEnv, TreeState};
use crate::toggles::Component;

/// Maximum number of globally valid cuts retained in [`GlobalCutPool`].
pub(super) const MAX_POOL_CUTS: usize = 1_024;
/// Number of consecutive inactive LP checks before an LP cut becomes eligible for deactivation.
pub(super) const CUT_INACTIVE_AGE_LIMIT: u32 = 4;
/// Maximum number of violated pooled cuts temporarily injected into a single shallow node LP.
pub(super) const MAX_REACTIVATED_CUTS: usize = 8;
/// Deterministic node cadence for scanning the global cut pool during B&B.
pub(super) const CUT_REACTIVATE_CADENCE: u64 = 32;
/// Maximum tree depth at which pooled global cuts are checked for reactivation.
pub(super) const CUT_REACTIVATE_MAX_DEPTH: u32 = 6;

const ACTIVE_SLACK_TOL: f64 = 1e-5;
const VIOL_REL_TOL: f64 = 1e-4;
const DEDUP_COS_TOL: f64 = 0.999;
const SELECT_COS_TOL: f64 = 0.92;
const MAX_REACTIVATE_LP_PCT: u64 = 5;

/// A globally valid linear cutting plane `sum_k vals[k] * x[cols[k]] <= rhs` in reduced space.
#[derive(Debug, Clone)]
pub(super) struct PooledCut {
    pub(super) cols: Vec<usize>,
    pub(super) vals: Vec<f64>,
    pub(super) rhs: f64,
    pub(super) norm: f64,
    pub(super) family: &'static str,
    pub(super) age: u32,
    pub(super) active_in_lp: bool,
    pub(super) lp_row: Option<usize>,
    pub(super) times_reactivated: u32,
}

/// Compact deterministic pool of globally valid cuts with aging and reactivation.
#[derive(Debug, Clone)]
pub(super) struct GlobalCutPool {
    cuts: Vec<PooledCut>,
    max_cuts: usize,
    pub(super) reactivation_lp_iters: u64,
    pub(super) total_reactivations: u64,
    pub(super) total_deactivations: u64,
}

impl GlobalCutPool {
    pub(super) const fn with_limit(max_cuts: usize) -> Self {
        Self {
            cuts: Vec::new(),
            max_cuts,
            reactivation_lp_iters: 0,
            total_reactivations: 0,
            total_deactivations: 0,
        }
    }

    pub(super) const fn new() -> Self {
        Self::with_limit(MAX_POOL_CUTS)
    }

    /// Seeds the pool from globally valid root cuts already present in `lp` (`orig_row_map[r].is_none()`).
    pub(super) fn from_root_lp(lp: &LpProblem) -> Self {
        let mut pool = Self::new();
        for r in 0..lp.num_rows {
            if lp.orig_row_map[r].is_some() {
                continue;
            }
            if lp.row_lhs[r].is_finite() || !lp.row_rhs[r].is_finite() {
                continue;
            }
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let cols = lp.row_cols[start..end].to_vec();
            let vals = lp.row_vals[start..end].to_vec();
            pool.insert_global_cut(cols, vals, lp.row_rhs[r], "root_pool", true, Some(r));
        }
        pool
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.cuts.len()
    }

    pub(super) fn inactive_count(&self) -> usize {
        self.cuts.iter().filter(|c| !c.active_in_lp).count()
    }

    pub(super) fn aged_active_count(&self) -> usize {
        self.cuts
            .iter()
            .filter(|c| c.active_in_lp && c.age >= CUT_INACTIVE_AGE_LIMIT && c.lp_row.is_some())
            .count()
    }

    #[cfg(test)]
    pub(super) fn cuts(&self) -> &[PooledCut] {
        &self.cuts
    }

    /// Inserts a globally valid cut `sum vals[k] * x[cols[k]] <= rhs` into the pool.
    ///
    /// Caller MUST guarantee the cut is valid globally on the root domain (never a local child cut).
    pub(super) fn insert_global_cut(
        &mut self,
        cols: Vec<usize>,
        vals: Vec<f64>,
        rhs: f64,
        family: &'static str,
        active_in_lp: bool,
        lp_row: Option<usize>,
    ) -> bool {
        if self.max_cuts == 0 || !rhs.is_finite() || cols.len() != vals.len() || cols.is_empty() {
            return false;
        }
        let Some((c_cols, c_vals, norm)) = canonicalize_cut(cols, vals) else {
            return false;
        };

        for existing in &mut self.cuts {
            if sorted_cosine(
                &existing.cols,
                &existing.vals,
                existing.norm,
                &c_cols,
                &c_vals,
                norm,
            ) >= DEDUP_COS_TOL
            {
                if rhs / norm < existing.rhs / existing.norm - 1e-6 && !existing.active_in_lp {
                    existing.cols = c_cols;
                    existing.vals = c_vals;
                    existing.rhs = rhs;
                    existing.norm = norm;
                    existing.family = family;
                }
                if active_in_lp && !existing.active_in_lp {
                    existing.active_in_lp = true;
                    existing.lp_row = lp_row;
                }
                existing.age = 0;
                return false;
            }
        }

        if self.cuts.len() >= self.max_cuts {
            let evict_idx = self
                .cuts
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.active_in_lp)
                .max_by(|(ia, a), (ib, b)| {
                    a.age
                        .cmp(&b.age)
                        .then_with(|| b.times_reactivated.cmp(&a.times_reactivated))
                        .then_with(|| ib.cmp(ia))
                })
                .map(|(idx, _)| idx);
            let Some(idx) = evict_idx else {
                return false;
            };
            self.cuts.swap_remove(idx);
        }

        self.cuts.push(PooledCut {
            cols: c_cols,
            vals: c_vals,
            rhs,
            norm,
            family,
            age: 0,
            active_in_lp,
            lp_row: if active_in_lp { lp_row } else { None },
            times_reactivated: 0,
        });
        true
    }

    /// Updates cut ages against a primal LP point: tight/violated cuts reset age to 0,
    /// while strictly slack cuts increment age.
    pub(super) fn update_ages(&mut self, primal: &[f64]) {
        for cut in &mut self.cuts {
            let act = eval_cut_activity(&cut.cols, &cut.vals, primal);
            let slack = cut.rhs - act;
            if slack <= ACTIVE_SLACK_TOL {
                cut.age = 0;
            } else {
                cut.age = cut.age.saturating_add(1);
            }
        }
    }

    /// Removes active root-cut rows with `age >= CUT_INACTIVE_AGE_LIMIT` from `lp` while
    /// retaining them in this pool as inactive cuts eligible for future reactivation.
    ///
    /// Caller MUST rebuild any `DualSimplexSolver`, `FbbtWork`, and discard stale `Basis`
    /// handles referencing old row indices (e.g., at a deterministic tree restart).
    pub(super) fn deactivate_aged_from_lp(&mut self, lp: &mut LpProblem) -> usize {
        let mut keep_row = vec![true; lp.num_rows];
        let mut to_remove = 0usize;
        for cut in &self.cuts {
            if cut.active_in_lp
                && cut.age >= CUT_INACTIVE_AGE_LIMIT
                && let Some(r) = cut.lp_row
                && r < lp.num_rows
                && lp.orig_row_map[r].is_none()
                && keep_row[r]
            {
                keep_row[r] = false;
                to_remove += 1;
            }
        }
        if to_remove == 0 {
            return 0;
        }

        let new_row_idx = compact_lp_rows(lp, &keep_row);
        for cut in &mut self.cuts {
            if let Some(old_r) = cut.lp_row {
                if let Some(new_r) = new_row_idx.get(old_r).copied().flatten() {
                    cut.lp_row = Some(new_r);
                } else {
                    cut.active_in_lp = false;
                    cut.lp_row = None;
                    self.total_deactivations += 1;
                }
            }
        }
        to_remove
    }

    /// Selects up to `max_cuts` inactive pooled cuts violated by `> 1e-4 * (1 + |rhs|)` at `primal`,
    /// ranked deterministically by efficacy with orthogonality filtering.
    pub(super) fn select_violated_cuts(&self, primal: &[f64], max_cuts: usize) -> Vec<usize> {
        if max_cuts == 0 || self.cuts.is_empty() {
            return Vec::new();
        }
        let mut cands: Vec<(usize, f64)> = Vec::new();
        for (idx, cut) in self.cuts.iter().enumerate() {
            if cut.active_in_lp {
                continue;
            }
            let act = eval_cut_activity(&cut.cols, &cut.vals, primal);
            let viol = act - cut.rhs;
            if viol > VIOL_REL_TOL * (1.0 + cut.rhs.abs()) {
                let eff = viol / cut.norm;
                if eff.is_finite() && eff > 0.0 {
                    cands.push((idx, eff));
                }
            }
        }
        if cands.is_empty() {
            return Vec::new();
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut selected: Vec<usize> = Vec::with_capacity(max_cuts.min(cands.len()));
        for (idx, _) in cands {
            if selected.len() >= max_cuts {
                break;
            }
            let cand = &self.cuts[idx];
            let too_parallel = selected.iter().any(|&s_idx| {
                let s = &self.cuts[s_idx];
                sorted_cosine(&s.cols, &s.vals, s.norm, &cand.cols, &cand.vals, cand.norm).abs()
                    > SELECT_COS_TOL
            });
            if !too_parallel {
                selected.push(idx);
            }
        }
        selected
    }

    pub(super) fn mark_reactivated(&mut self, indices: &[usize], primal_after: Option<&[f64]>) {
        for &idx in indices {
            if let Some(cut) = self.cuts.get_mut(idx) {
                cut.times_reactivated = cut.times_reactivated.saturating_add(1);
                self.total_reactivations += 1;
                let reset_age = match primal_after {
                    Some(x) => {
                        cut.rhs - eval_cut_activity(&cut.cols, &cut.vals, x) <= ACTIVE_SLACK_TOL
                    }
                    None => true,
                };
                if reset_age {
                    cut.age = 0;
                }
            }
        }
    }
}

fn canonicalize_cut(cols: Vec<usize>, vals: Vec<f64>) -> Option<(Vec<usize>, Vec<f64>, f64)> {
    let mut pairs: Vec<(usize, f64)> = cols
        .into_iter()
        .zip(vals)
        .filter(|&(_, v)| v.is_finite() && v.abs() > 1e-12)
        .collect();
    if pairs.is_empty() {
        return None;
    }
    pairs.sort_unstable_by_key(|&(c, _)| c);
    let mut out_cols = Vec::with_capacity(pairs.len());
    let mut out_vals = Vec::with_capacity(pairs.len());
    let mut norm_sq = 0.0_f64;
    for (c, v) in pairs {
        if let Some(&last_c) = out_cols.last()
            && last_c == c
        {
            if let Some(last_v) = out_vals.last_mut() {
                *last_v += v;
            }
        } else {
            out_cols.push(c);
            out_vals.push(v);
        }
    }
    let mut write = 0usize;
    for read in 0..out_cols.len() {
        let v = out_vals[read];
        if v.is_finite() && v.abs() > 1e-12 {
            out_cols[write] = out_cols[read];
            out_vals[write] = v;
            norm_sq += v * v;
            write += 1;
        }
    }
    out_cols.truncate(write);
    out_vals.truncate(write);
    let norm = norm_sq.sqrt();
    if out_cols.is_empty() || !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some((out_cols, out_vals, norm))
}

#[inline]
fn eval_cut_activity(cols: &[usize], vals: &[f64], primal: &[f64]) -> f64 {
    let mut act = 0.0_f64;
    for (&c, &a) in cols.iter().zip(vals.iter()) {
        if let Some(&x) = primal.get(c) {
            act += a * x;
        }
    }
    act
}

fn sorted_cosine(c1: &[usize], v1: &[f64], n1: f64, c2: &[usize], v2: &[f64], n2: f64) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut dot = 0.0_f64;
    while i < c1.len() && j < c2.len() {
        match c1[i].cmp(&c2[j]) {
            std::cmp::Ordering::Equal => {
                dot += v1[i] * v2[j];
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    dot / (n1 * n2)
}

fn compact_lp_rows(lp: &mut LpProblem, keep_row: &[bool]) -> Vec<Option<usize>> {
    let old_m = lp.num_rows;
    let mut new_idx = vec![None; old_m];
    let mut row_lhs = Vec::with_capacity(old_m);
    let mut row_rhs = Vec::with_capacity(old_m);
    let mut orig_row_map = Vec::with_capacity(old_m);
    let mut row_starts = Vec::with_capacity(old_m + 1);
    let mut row_cols = Vec::with_capacity(lp.row_cols.len());
    let mut row_vals = Vec::with_capacity(lp.row_vals.len());
    row_starts.push(0);

    for r in 0..old_m {
        if !keep_row[r] {
            continue;
        }
        new_idx[r] = Some(row_lhs.len());
        row_lhs.push(lp.row_lhs[r]);
        row_rhs.push(lp.row_rhs[r]);
        orig_row_map.push(lp.orig_row_map[r]);
        let s = lp.row_starts[r];
        let e = lp.row_starts[r + 1];
        row_cols.extend_from_slice(&lp.row_cols[s..e]);
        row_vals.extend_from_slice(&lp.row_vals[s..e]);
        row_starts.push(row_cols.len());
    }

    let new_m = row_lhs.len();
    let (col_starts, col_rows, col_vals) =
        csr_to_csc(new_m, lp.num_cols, &row_starts, &row_cols, &row_vals);
    lp.num_rows = new_m;
    lp.row_lhs = row_lhs;
    lp.row_rhs = row_rhs;
    lp.orig_row_map = orig_row_map;
    lp.row_starts = row_starts;
    lp.row_cols = row_cols;
    lp.row_vals = row_vals;
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;
    new_idx
}

pub(super) fn paranoia_verify_global_cuts(
    debug_sol: Option<&DebugSolution>,
    reduced_to_orig: &[usize],
    pool: &GlobalCutPool,
    indices: &[usize],
    label: &str,
) {
    let Some(dbg) = debug_sol else { return };
    for &idx in indices {
        let cut = &pool.cuts[idx];
        let orig_cols: Vec<ColIdx> = cut
            .cols
            .iter()
            .map(|&c| ColIdx(reduced_to_orig[c] as u32))
            .collect();
        dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
    }
}

fn should_scan_global_pool(env: &TreeEnv<'_>, st: &TreeState, depth: u32) -> bool {
    if depth > CUT_REACTIVATE_MAX_DEPTH
        || st.global_cut_pool.inactive_count() == 0
        || env.budget.is_time_exceeded()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return false;
    }
    if depth > 0 && !st.nodes_processed.is_multiple_of(CUT_REACTIVATE_CADENCE) {
        return false;
    }
    let pct_cap = (st.metrics.lp_iters.saturating_mul(MAX_REACTIVATE_LP_PCT) / 100).max(200);
    st.global_cut_pool.reactivation_lp_iters < pct_cap
}

/// Scans [`GlobalCutPool`] on a shallow B&B node and temporarily solves a local LP copy
/// with up to [`MAX_REACTIVATED_CUTS`] violated globally valid cuts.
///
/// Updates `*node_safe_min_dual` on bound improvement and returns `true` iff the node was fathomed.
pub(super) fn try_reactivate_global_pool_cuts(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    lp_sol: &LpSolution,
    dbg_in_node: bool,
    node_safe_min_dual: &mut f64,
) -> bool {
    if !env.config.toggles.is_enabled(Component::GlobalCutPool) {
        return false;
    }
    if st.nodes_processed.is_multiple_of(CUT_REACTIVATE_CADENCE) {
        st.global_cut_pool.update_ages(&lp_sol.primal);
    }
    if !should_scan_global_pool(env, st, node.depth) {
        return false;
    }
    let selected = st
        .global_cut_pool
        .select_violated_cuts(&lp_sol.primal, MAX_REACTIVATED_CUTS);
    if selected.is_empty() {
        return false;
    }

    paranoia_verify_global_cuts(
        env.debug_sol,
        &st.map.reduced_to_orig,
        &st.global_cut_pool,
        &selected,
        "global_cut_pool_reactivate",
    );

    let max_iters = env.budget.remaining_lp_iters(st.metrics.lp_iters, 200) as u64;
    if max_iters == 0 {
        return false;
    }

    let t0 = Timer::start();
    let mut local_lp = st.lp.clone();
    local_lp.col_lb.copy_from_slice(&st.node_lb);
    local_lp.col_ub.copy_from_slice(&st.node_ub);
    let batch: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = selected
        .iter()
        .map(|&idx| {
            let c = &st.global_cut_pool.cuts[idx];
            (c.cols.clone(), c.vals.clone(), f64::NEG_INFINITY, c.rhs)
        })
        .collect();
    let added = local_lp.add_rows_batch(&batch);
    if added == 0 {
        return false;
    }
    let mut local_basis = lp_sol.basis.clone();
    local_basis.extend_for_new_rows(local_lp.num_cols, added);

    let base_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config
            .seed
            .wrapping_add(node.id.0.wrapping_mul(17))
            .wrapping_add(0xC07),
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let cfg = LpConfig {
        max_iters,
        time_limit_s: env.budget.lp_time_limit_s(0.02),
        ..base_cfg
    };
    let sol = solve_lp_with_basis(&local_lp, &local_basis, &cfg);
    st.metrics.lp_iters += sol.iters;
    st.global_cut_pool.reactivation_lp_iters += sol.iters;
    st.metrics.telemetry.lp.merge(&sol.telemetry);
    st.metrics.cuts_s += t0.elapsed_s();
    process_reactivated_lp_outcome(
        env,
        st,
        node.id,
        &selected,
        &sol,
        dbg_in_node,
        node_safe_min_dual,
    )
}

fn process_reactivated_lp_outcome(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_id: crate::index::NodeId,
    selected: &[usize],
    sol: &LpSolution,
    dbg_in_node: bool,
    node_safe_min_dual: &mut f64,
) -> bool {
    match sol.status {
        LpStatus::Infeasible | LpStatus::DualCutoff => {
            paranoia_assert_node_not_pruned(dbg_in_node, "global_cut_pool_fathom");
            st.global_cut_pool.mark_reactivated(selected, None);
            if sol.status == LpStatus::Infeasible {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            } else {
                st.metrics.telemetry.search.nodes_pruned_bound += 1;
            }
            st.plunge_steps = 0;
            true
        }
        LpStatus::Optimal => {
            st.global_cut_pool
                .mark_reactivated(selected, Some(&sol.primal));
            let cand_dual = node_safe_dual(
                sol,
                *node_safe_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            if dbg_in_node && let Some(dbg) = env.debug_sol {
                dbg.check_min_dual(env.orig_problem, cand_dual, "global_cut_pool_dual");
            }
            if cand_dual > *node_safe_min_dual {
                let gain = cand_dual - *node_safe_min_dual;
                *node_safe_min_dual = cand_dual;
                st.metrics
                    .telemetry
                    .record_cut_bound_gain("global_pool_reactivated", gain);
            }
            try_admit_local_cut_primal(env, st, node_id, &sol.primal);
            if st
                .inc
                .min_obj
                .is_some_and(|bm| gap_closed(bm, *node_safe_min_dual))
            {
                st.metrics.telemetry.search.nodes_pruned_bound += 1;
                st.plunge_steps = 0;
                return true;
            }
            false
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{LpConfig, solve_lp};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn make_knapsack_3bin() -> (MipProblem, LpProblem) {
        // min -x0 - x1 - x2 s.t. 2 x0 + 2 x1 + 2 x2 <= 3, x in {0,1}^3.
        // LP relaxation: x = (0.5, 0.5, 0.5), obj = -1.5.
        // Globally valid cut: x0 + x1 + x2 <= 1 -> LP obj becomes -1.0 (exact MIP optimum!).
        let vars = (0..3)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "r0".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 3.0,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
            vals: vec![2.0, 2.0, 2.0],
        }];
        let mip = MipProblem::new(
            "pool_knap".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        (mip, lp)
    }

    #[test]
    fn global_cut_pool_aging_deactivation_and_reactivation_improves_dual_with_paranoia() {
        let (_mip, mut lp) = make_knapsack_3bin();
        // Add globally valid cut x0 + x1 + x2 <= 1 as a root cut row (orig_row_map = None).
        lp.add_row(&[0, 1, 2], &[1.0, 1.0, 1.0], f64::NEG_INFINITY, 1.0);
        assert_eq!(lp.num_rows, 2);

        let mut pool = GlobalCutPool::from_root_lp(&lp);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.inactive_count(), 0);

        // Simulate 4 checks where the cut is strictly slack (x = (0, 0, 0) -> slack = 1.0 > 1e-5).
        for step in 1..=CUT_INACTIVE_AGE_LIMIT {
            pool.update_ages(&[0.0, 0.0, 0.0]);
            assert_eq!(pool.cuts()[0].age, step);
        }
        assert_eq!(pool.aged_active_count(), 1);

        // Deactivate aged cut from LP: original row stays, cut moves to inactive pool!
        let removed = pool.deactivate_aged_from_lp(&mut lp);
        assert_eq!(removed, 1);
        assert_eq!(lp.num_rows, 1);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.inactive_count(), 1);
        assert_eq!(pool.total_deactivations, 1);

        // Solve fractional node LP without the deactivated cut: obj = -1.5.
        let base_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(base_sol.status, LpStatus::Optimal);
        assert!((base_sol.obj_value - (-1.5)).abs() < 1e-6);

        // Pool detects the deactivated cut as violated at the fractional LP solution.
        let violated = pool.select_violated_cuts(&base_sol.primal, MAX_REACTIVATED_CUTS);
        assert_eq!(violated, vec![0]);

        // Verify under paranoia against optimal feasible solution x* = (1, 0, 0).
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        paranoia_verify_global_cuts(Some(&dbg), &[0, 1, 2], &pool, &violated, "unit_test_pool");

        // Temporarily inject reactivated cut into a local LP copy and verify dual improves -1.5 -> -1.0.
        let mut local_lp = lp.clone();
        let cut = &pool.cuts()[violated[0]];
        local_lp.add_row(&cut.cols, &cut.vals, f64::NEG_INFINITY, cut.rhs);
        let mut local_basis = base_sol.basis.clone();
        local_basis.extend_for_new_rows(local_lp.num_cols, 1);
        let react_sol = solve_lp_with_basis(&local_lp, &local_basis, &LpConfig::default());
        assert_eq!(react_sol.status, LpStatus::Optimal);
        assert!(base_sol.safe_dual_bound.is_some());
        assert!(react_sol.safe_dual_bound.is_some());
        let base_dual = base_sol
            .safe_dual_bound
            .map_or(f64::NEG_INFINITY, crate::types::ExactLpDual::value);
        let react_dual = react_sol
            .safe_dual_bound
            .map_or(f64::NEG_INFINITY, crate::types::ExactLpDual::value);
        assert!(
            react_dual > base_dual + 0.4,
            "reactivated cut must strengthen certified dual bound: base={base_dual}, react={react_dual}"
        );
        assert!((react_dual - (-1.0)).abs() < 1e-6);

        // Mark reactivated and confirm age resets to 0 since cut is now tight.
        pool.mark_reactivated(&violated, Some(&react_sol.primal));
        assert_eq!(pool.cuts()[0].age, 0);
        assert_eq!(pool.cuts()[0].times_reactivated, 1);
        // Shared LP remains untouched (still 1 row).
        assert_eq!(lp.num_rows, 1);
    }

    #[test]
    fn global_cut_pool_respects_capacity_limit_and_resets_age_when_tight() {
        let mut pool = GlobalCutPool::with_limit(4);
        for i in 0..4 {
            assert!(pool.insert_global_cut(vec![i], vec![1.0], 1.0, "test", false, None));
        }
        // Make cut 0 tight (age stays 0) and cuts 1..3 slack (age increments).
        for _ in 0..3 {
            pool.update_ages(&[1.0, 0.0, 0.0, 0.0, 0.0]);
        }
        assert_eq!(pool.cuts()[0].age, 0);
        assert_eq!(pool.cuts()[1].age, 3);

        // Inserting a 5th cut evicts an aged inactive cut while preserving the tight cut 0.
        assert!(pool.insert_global_cut(vec![4], vec![1.0], 1.0, "test", false, None));
        assert_eq!(pool.len(), 4);
        assert!(pool.cuts().iter().any(|c| c.cols == vec![0]));
    }
}
