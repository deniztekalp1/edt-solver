use crate::cuts::ActiveCutTable;
use crate::cuts::tree_sep::CutRowObs;
pub use crate::cuts::{Cut, CutId, CutLocation, CutPolicy, CutPoolLimits, CutScope, GlobalCut};
use crate::lp::{Basis, LpProblem};
use crate::stats::CutPoolTelemetry;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, Default)]
pub struct CutUsageStats {
    pub active_solves: u32,
    pub reactivations: u32,
    pub dual_contrib: f64,
    pub last_slack: f64,
    pub last_dual: f64,
}

#[derive(Debug, Clone)]
pub struct StoredCut {
    pub id: CutId,
    pub family: &'static str,
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
    pub rhs: f64,
    pub norm: f64,
    pub scope: CutScope,
    pub location: CutLocation,
    pub stats: CutUsageStats,
    bucket_key: CutBucketKey,
}

impl StoredCut {
    #[inline]
    fn utility_per_nnz(&self) -> f64 {
        let util = self.stats.dual_contrib
            + f64::from(self.stats.active_solves) * 0.1
            + f64::from(self.stats.reactivations) * 0.25;
        util / (self.cols.len().max(1) as f64)
    }
}

#[derive(Debug, Clone)]
pub struct GlobalCutPool {
    model_generation: u64,
    next_id: u32,
    policy: CutPolicy,
    cuts: BTreeMap<CutId, StoredCut>,
    buckets: BTreeMap<CutBucketKey, Vec<CutId>>,
    pinned_selected: BTreeSet<CutId>,
    total_nnz: usize,
    pooled_count: usize,
    stats: CutPoolTelemetry,
}

impl Default for GlobalCutPool {
    fn default() -> Self {
        Self::new(0, CutPolicy::default())
    }
}

impl GlobalCutPool {
    #[must_use]
    pub const fn new(model_generation: u64, policy: CutPolicy) -> Self {
        Self {
            model_generation,
            next_id: 0,
            policy,
            cuts: BTreeMap::new(),
            buckets: BTreeMap::new(),
            pinned_selected: BTreeSet::new(),
            total_nnz: 0,
            pooled_count: 0,
            stats: CutPoolTelemetry::zero(),
        }
    }

    #[must_use]
    pub const fn model_generation(&self) -> u64 {
        self.model_generation
    }

    #[must_use]
    pub const fn policy(&self) -> CutPolicy {
        self.policy
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    #[must_use]
    pub const fn total_nnz(&self) -> usize {
        self.total_nnz
    }

    #[must_use]
    pub const fn stats(&self) -> CutPoolTelemetry {
        self.stats
    }

    #[inline]
    #[must_use]
    pub const fn has_pooled(&self) -> bool {
        self.pooled_count > 0
    }

    #[must_use]
    pub fn get(&self, id: CutId) -> Option<&StoredCut> {
        self.cuts.get(&id)
    }

    pub fn ensure_generation(&mut self, model_generation: u64) {
        if self.model_generation == model_generation {
            return;
        }
        self.model_generation = model_generation;
        self.cuts.clear();
        self.buckets.clear();
        self.pinned_selected.clear();
        self.total_nnz = 0;
        self.pooled_count = 0;
    }

    pub fn clear_selected_pins(&mut self) {
        if !self.pinned_selected.is_empty() {
            self.pinned_selected.clear();
            self.enforce_limits(None);
        }
    }

    pub fn insert(&mut self, global_cut: GlobalCut) -> CutId {
        let (cut, scope) = global_cut.into_parts();
        let norm = cut_norm(&cut);
        let key = bucket_key(&cut.cols, &cut.vals, norm);
        let new_norm_rhs = cut.rhs / norm.max(1e-12);

        if let Some(bucket) = self.buckets.get(&key) {
            for &existing_id in bucket {
                let Some(existing) = self.cuts.get_mut(&existing_id) else {
                    continue;
                };
                if !approx_coeffs_match(
                    &existing.cols,
                    &existing.vals,
                    existing.norm,
                    &cut.cols,
                    &cut.vals,
                    norm,
                ) {
                    continue;
                }
                let old_norm_rhs = existing.rhs / existing.norm.max(1e-12);
                if new_norm_rhs < old_norm_rhs - 1e-9 {
                    if matches!(existing.location, CutLocation::Pooled { .. })
                        && !self.pinned_selected.contains(&existing_id)
                        && scope.covers(existing.scope)
                    {
                        existing.vals = cut.vals;
                        existing.rhs = cut.rhs;
                        existing.norm = norm;
                        existing.family = cut.family;
                        existing.scope = scope;
                        existing.location = CutLocation::Pooled { pool_age: 0 };
                        return existing_id;
                    }
                    continue;
                }
                if (new_norm_rhs - old_norm_rhs).abs() <= 1e-9 {
                    if !existing.scope.covers(scope) {
                        if !exact_implies(
                            &existing.cols,
                            &existing.vals,
                            existing.rhs,
                            &cut.cols,
                            &cut.vals,
                            cut.rhs,
                        ) {
                            continue;
                        }
                        existing.scope = merge_more_general_scope(existing.scope, scope);
                    }
                    if let CutLocation::Pooled { pool_age } = &mut existing.location {
                        *pool_age = 0;
                    }
                    return existing_id;
                }
                if existing.scope.covers(scope) {
                    if let CutLocation::Pooled { pool_age } = &mut existing.location {
                        *pool_age = 0;
                    }
                    return existing_id;
                }
            }
        }

        self.insert_fresh(
            cut,
            scope,
            norm,
            key,
            CutLocation::Pooled { pool_age: 0 },
            true,
        )
    }

    /// Inserts a cut that was just appended to the LP at `lp_row`, guaranteeing a unique `InLp`
    /// [`CutId`] that never aliases an already-`InLp`, pinned, or non-identical `Pooled` cut.
    pub fn insert_in_lp(
        &mut self,
        global_cut: GlobalCut,
        lp_row: usize,
        record_stats: bool,
    ) -> CutId {
        let (cut, scope) = global_cut.into_parts();
        let norm = cut_norm(&cut);
        let key = bucket_key(&cut.cols, &cut.vals, norm);

        if record_stats && let Some(bucket) = self.buckets.get(&key) {
            for &existing_id in bucket {
                if self.pinned_selected.contains(&existing_id) {
                    continue;
                }
                let Some(existing) = self.cuts.get_mut(&existing_id) else {
                    continue;
                };
                if !matches!(existing.location, CutLocation::Pooled { .. }) {
                    continue;
                }
                if exact_identical(
                    &existing.cols,
                    &existing.vals,
                    existing.rhs,
                    &cut.cols,
                    &cut.vals,
                    cut.rhs,
                ) {
                    existing.scope = merge_more_general_scope(existing.scope, scope);
                    self.pooled_count = self.pooled_count.saturating_sub(1);
                    existing.location = CutLocation::InLp { lp_row, lp_age: 0 };
                    return existing_id;
                }
            }
        }

        self.insert_fresh(
            cut,
            scope,
            norm,
            key,
            CutLocation::InLp { lp_row, lp_age: 0 },
            record_stats,
        )
    }

    fn insert_fresh(
        &mut self,
        cut: Cut,
        scope: CutScope,
        norm: f64,
        key: CutBucketKey,
        location: CutLocation,
        record_stats: bool,
    ) -> CutId {
        let id = CutId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        let nnz = cut.cols.len();
        self.total_nnz += nnz;
        if matches!(location, CutLocation::Pooled { .. }) {
            self.pooled_count += 1;
        }
        if record_stats {
            self.stats.pool_inserted += 1;
            self.stats.pool_peak_nnz = self.stats.pool_peak_nnz.max(self.total_nnz);
        }
        self.cuts.insert(
            id,
            StoredCut {
                id,
                family: cut.family,
                cols: cut.cols,
                vals: cut.vals,
                rhs: cut.rhs,
                norm,
                scope,
                location,
                stats: CutUsageStats::default(),
                bucket_key: key,
            },
        );
        self.buckets.entry(key).or_default().push(id);
        self.enforce_limits(Some(id));
        id
    }

    pub fn insert_lp_row(
        &mut self,
        lp: &LpProblem,
        row: usize,
        family: &'static str,
        scope: CutScope,
        record_stats: bool,
    ) -> Option<CutId> {
        let start = lp.row_starts[row];
        let end = lp.row_starts[row + 1];
        let cols = lp.row_cols[start..end].to_vec();
        let vals = lp.row_vals[start..end].to_vec();
        let norm = vals.iter().map(|v| v * v).sum::<f64>().sqrt();
        if cols.is_empty() || norm <= 1e-12 || !lp.row_rhs[row].is_finite() {
            return None;
        }
        let gcut = GlobalCut::try_certify(
            Cut {
                cols,
                vals,
                rhs: lp.row_rhs[row],
                efficacy: 0.0,
                norm,
                family,
            },
            scope,
        )?;
        Some(self.insert_in_lp(gcut, row, record_stats))
    }

    pub fn mark_in_lp(&mut self, id: CutId, lp_row: usize, is_reentry: bool) -> bool {
        self.pinned_selected.remove(&id);
        let Some(entry) = self.cuts.get_mut(&id) else {
            debug_assert!(false, "mark_in_lp called for missing CutId {id:?}");
            return false;
        };
        if matches!(entry.location, CutLocation::Pooled { .. }) {
            self.pooled_count = self.pooled_count.saturating_sub(1);
        }
        entry.location = CutLocation::InLp { lp_row, lp_age: 0 };
        if is_reentry {
            entry.stats.reactivations = entry.stats.reactivations.saturating_add(1);
            self.stats.pool_reentered += 1;
        }
        true
    }

    pub fn retire_from_lp(&mut self, id: CutId, retain_in_pool: bool) {
        if !retain_in_pool {
            self.remove_entry(id);
            return;
        }
        if let Some(entry) = self.cuts.get_mut(&id) {
            if !matches!(entry.location, CutLocation::Pooled { .. }) {
                self.pooled_count += 1;
            }
            entry.location = CutLocation::Pooled { pool_age: 0 };
            self.stats.lp_retired_to_pool += 1;
        }
        self.enforce_limits(None);
    }

    fn record_cut_obs(&mut self, id: CutId, lp_row: usize, o: CutRowObs) {
        if let Some(entry) = self.cuts.get_mut(&id) {
            if matches!(entry.location, CutLocation::Pooled { .. }) {
                self.pooled_count = self.pooled_count.saturating_sub(1);
            }
            entry.stats.last_slack = o.slack;
            entry.stats.last_dual = o.dual_abs;
            let prev_lp_age = match entry.location {
                CutLocation::InLp { lp_age, .. } => lp_age,
                CutLocation::Pooled { .. } => 0,
            };
            if o.is_tight {
                entry.stats.active_solves = entry.stats.active_solves.saturating_add(1);
                entry.stats.dual_contrib += o.dual_abs;
                entry.location = CutLocation::InLp { lp_row, lp_age: 0 };
            } else {
                entry.location = CutLocation::InLp {
                    lp_row,
                    lp_age: prev_lp_age.saturating_add(1),
                };
            }
        }
    }

    pub fn apply_lp_activity_obs(&mut self, obs: &[CutRowObs], active: &ActiveCutTable) {
        for (idx, (&id, &o)) in active.row_cuts.iter().zip(obs.iter()).enumerate() {
            self.record_cut_obs(id, active.orig_num_rows + idx, o);
        }
    }

    pub fn update_lp_activity(
        &mut self,
        lp: &LpProblem,
        basis: &Basis,
        primal: &[f64],
        row_duals: &[f64],
        active: &ActiveCutTable,
        protect_degenerate: bool,
    ) {
        let n = lp.num_cols;
        let m = lp.num_rows;
        if basis.var_status.len() != n + m {
            return;
        }
        for (idx, &id) in active.row_cuts.iter().enumerate() {
            let r = active.orig_num_rows + idx;
            if r >= m {
                break;
            }
            let slack = row_le_slack(lp, r, primal);
            let dual_abs = row_duals.get(r).copied().unwrap_or(0.0).abs();
            let is_basic = basis.var_status[n + r].is_basic();
            let is_tight = !is_basic
                || (protect_degenerate
                    && (slack <= self.policy.degenerate_slack_tol || dual_abs > 1e-9));
            self.record_cut_obs(
                id,
                r,
                CutRowObs {
                    is_tight,
                    slack,
                    dual_abs,
                },
            );
        }
    }

    #[must_use]
    pub fn should_retire_row(&self, id: CutId, min_lp_age: u16, protect_degenerate: bool) -> bool {
        let Some(entry) = self.cuts.get(&id) else {
            return true;
        };
        let CutLocation::InLp { lp_age, .. } = entry.location else {
            return true;
        };
        if lp_age < min_lp_age {
            return false;
        }
        if protect_degenerate && entry.stats.last_slack <= self.policy.degenerate_slack_tol {
            return false;
        }
        true
    }

    pub fn sync_lp_rows(&mut self, active: &ActiveCutTable) {
        for (idx, &id) in active.row_cuts.iter().enumerate() {
            if let Some(entry) = self.cuts.get_mut(&id)
                && let CutLocation::InLp { lp_row, .. } = &mut entry.location
            {
                *lp_row = active.orig_num_rows + idx;
            }
        }
    }

    /// Scans `Pooled` cuts against `primal`, evicts expired entries, pins the returned IDs against
    /// eviction/aliasing until `mark_in_lp` or `clear_selected_pins`, and returns up to `max_out`
    /// violated cuts ordered by `(efficacy desc, id asc)`.
    pub fn separate(
        &mut self,
        primal: &[f64],
        cur_inc_min_obj: Option<f64>,
        max_out: usize,
    ) -> Vec<(CutId, Cut)> {
        self.separate_with_min_efficacy(
            primal,
            cur_inc_min_obj,
            self.policy.min_reactivate_efficacy,
            max_out,
        )
    }

    /// Scans `Pooled` cuts against `primal` with an explicit minimum efficacy threshold and pins
    /// the returned IDs until `mark_in_lp` or `clear_selected_pins`.
    pub fn separate_with_min_efficacy(
        &mut self,
        primal: &[f64],
        cur_inc_min_obj: Option<f64>,
        min_efficacy: f64,
        max_out: usize,
    ) -> Vec<(CutId, Cut)> {
        self.pinned_selected.clear();
        let mut violated: Vec<(CutId, f64)> = Vec::new();
        let mut expired: Vec<CutId> = Vec::new();
        let mut touched_nnz = 0usize;

        for (&id, entry) in &mut self.cuts {
            let CutLocation::Pooled { pool_age } = &mut entry.location else {
                continue;
            };
            if !entry.scope.is_valid_for_cutoff(cur_inc_min_obj) {
                continue;
            }
            touched_nnz += entry.cols.len();
            let mut lhs = 0.0;
            for (&c, &v) in entry.cols.iter().zip(entry.vals.iter()) {
                lhs += v * primal.get(c).copied().unwrap_or(0.0);
            }
            let eff = (lhs - entry.rhs) / entry.norm.max(1e-12);
            if eff >= min_efficacy {
                *pool_age = 0;
                violated.push((id, eff));
            } else {
                *pool_age = pool_age.saturating_add(1);
                if *pool_age > self.policy.pool_age_limit {
                    expired.push(id);
                }
            }
        }

        if touched_nnz > 0 {
            crate::work::add(touched_nnz as u64);
        }
        for id in expired {
            if self.remove_entry(id) {
                self.stats.pool_evicted += 1;
            }
        }

        violated.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        violated.truncate(max_out);
        let mut out = Vec::with_capacity(violated.len());
        for (id, eff) in violated {
            if let Some(e) = self.cuts.get(&id) {
                self.pinned_selected.insert(id);
                out.push((
                    id,
                    Cut {
                        cols: e.cols.clone(),
                        vals: e.vals.clone(),
                        rhs: e.rhs,
                        efficacy: eff,
                        norm: e.norm,
                        family: e.family,
                    },
                ));
            }
        }
        out
    }

    fn enforce_limits(&mut self, protect_id: Option<CutId>) {
        let max_cuts = self.policy.limits.max_cuts;
        let max_nnz = self.policy.limits.max_nnz;
        if self.cuts.len() <= max_cuts && self.total_nnz <= max_nnz {
            return;
        }
        let target_cuts = max_cuts - (max_cuts / 4);
        let target_nnz = max_nnz - (max_nnz / 4);
        let mut candidates: Vec<(u16, f64, usize, CutId)> = self
            .cuts
            .values()
            .filter_map(|e| {
                if protect_id == Some(e.id) || self.pinned_selected.contains(&e.id) {
                    return None;
                }
                let CutLocation::Pooled { pool_age } = e.location else {
                    return None;
                };
                Some((pool_age, e.utility_per_nnz(), e.cols.len(), e.id))
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        for (_, _, _, id) in candidates {
            if self.cuts.len() <= target_cuts && self.total_nnz <= target_nnz {
                break;
            }
            if self.remove_entry(id) {
                self.stats.pool_evicted += 1;
            }
        }
    }

    fn remove_entry(&mut self, id: CutId) -> bool {
        self.pinned_selected.remove(&id);
        let Some(removed) = self.cuts.remove(&id) else {
            return false;
        };
        self.total_nnz = self.total_nnz.saturating_sub(removed.cols.len());
        if matches!(removed.location, CutLocation::Pooled { .. }) {
            self.pooled_count = self.pooled_count.saturating_sub(1);
        }
        if let Some(bucket) = self.buckets.get_mut(&removed.bucket_key) {
            bucket.retain(|&x| x != id);
            if bucket.is_empty() {
                self.buckets.remove(&removed.bucket_key);
            }
        }
        true
    }
}

pub(super) type CutBucketKey = (usize, u64);

pub(super) fn cut_norm(cut: &Cut) -> f64 {
    if cut.norm > 1e-12 {
        cut.norm
    } else {
        cut.vals.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

pub(super) fn bucket_key(cols: &[usize], vals: &[f64], norm: f64) -> CutBucketKey {
    let inv = 1.0 / norm.max(1e-12);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (&c, &v) in cols.iter().zip(vals.iter()) {
        let q = (v * inv * 1e4).round() as i64;
        h ^= c as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= q as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (cols.len(), h)
}

pub(super) fn approx_coeffs_match(
    cols_a: &[usize],
    vals_a: &[f64],
    norm_a: f64,
    cols_b: &[usize],
    vals_b: &[f64],
    norm_b: f64,
) -> bool {
    if cols_a != cols_b {
        return false;
    }
    let inv_a = 1.0 / norm_a.max(1e-12);
    let inv_b = 1.0 / norm_b.max(1e-12);
    vals_a
        .iter()
        .zip(vals_b.iter())
        .all(|(&a, &b)| (a * inv_a - b * inv_b).abs() <= 1e-9)
}

pub(super) fn exact_implies(
    target_cols: &[usize],
    target_vals: &[f64],
    target_rhs: f64,
    src_cols: &[usize],
    src_vals: &[f64],
    src_rhs: f64,
) -> bool {
    target_cols == src_cols && target_vals == src_vals && src_rhs <= target_rhs
}

pub(super) fn exact_identical(
    cols_a: &[usize],
    vals_a: &[f64],
    rhs_a: f64,
    cols_b: &[usize],
    vals_b: &[f64],
    rhs_b: f64,
) -> bool {
    exact_implies(cols_a, vals_a, rhs_a, cols_b, vals_b, rhs_b)
        && exact_implies(cols_b, vals_b, rhs_b, cols_a, vals_a, rhs_a)
}

pub(super) fn merge_more_general_scope(a: CutScope, b: CutScope) -> CutScope {
    match (a, b) {
        (CutScope::Global, _) | (_, CutScope::Global) => CutScope::Global,
        (
            CutScope::CutoffDependent { cutoff_min_obj: ca },
            CutScope::CutoffDependent { cutoff_min_obj: cb },
        ) => CutScope::CutoffDependent {
            cutoff_min_obj: ca.max(cb),
        },
        (s, _) => s,
    }
}

pub(super) fn row_le_slack(lp: &LpProblem, row: usize, primal: &[f64]) -> f64 {
    let start = lp.row_starts[row];
    let end = lp.row_starts[row + 1];
    let mut act = 0.0;
    for k in start..end {
        act += lp.row_vals[k] * primal.get(lp.row_cols[k]).copied().unwrap_or(0.0);
    }
    lp.row_rhs[row] - act
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::RootCutCache;
    use crate::index::{ColIdx, NodeId};
    use crate::lp::{LpConfig, solve_lp};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn make_cut(cols: &[usize], vals: &[f64], rhs: f64, family: &'static str) -> Cut {
        let norm = vals.iter().map(|v| v * v).sum::<f64>().sqrt();
        Cut {
            cols: cols.to_vec(),
            vals: vals.to_vec(),
            rhs,
            efficacy: 0.1,
            norm,
            family,
        }
    }

    #[test]
    fn certifier_rejects_local_scope_and_accepts_global_and_cutoff() {
        let c = make_cut(&[0, 1], &[1.0, 1.0], 1.0, "cmir");
        assert!(GlobalCut::try_certify(c.clone(), CutScope::Local(NodeId(3))).is_none());
        assert!(GlobalCut::try_certify(c.clone(), CutScope::Global).is_some());
        assert!(
            GlobalCut::try_certify(
                c,
                CutScope::CutoffDependent {
                    cutoff_min_obj: 10.0
                }
            )
            .is_some()
        );
    }

    #[test]
    fn quantized_bucket_dedup_tightens_rhs_and_drops_weaker_duplicates() {
        let mut pool = GlobalCutPool::default();
        let id1 = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[2.0, 2.0],
            3.0,
            "cmir",
        )));
        let id2 = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.6,
            "cmir",
        )));
        assert_eq!(id1, id2);
        assert_eq!(pool.len(), 1);
        assert!(pool.get(id1).is_some_and(|c| (c.rhs - 3.0).abs() < 1e-12));

        let id3 = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.0,
            "clique",
        )));
        assert_eq!(id1, id3);
        assert_eq!(pool.len(), 1);
        assert!(
            pool.get(id1)
                .is_some_and(|c| (c.rhs - 1.0).abs() < 1e-12 && c.family == "clique")
        );
    }

    #[test]
    fn dedup_never_promotes_tighter_cutoff_dependent_cut_to_global_scope() {
        let mut pool = GlobalCutPool::default();
        let g_id = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            2.0,
            "cmir",
        )));
        let Some(c_tight) = GlobalCut::try_certify(
            make_cut(&[0, 1], &[1.0, 1.0], 1.0, "gmi"),
            CutScope::CutoffDependent {
                cutoff_min_obj: 10.0,
            },
        ) else {
            return;
        };
        let c_id = pool.insert(c_tight);
        assert_ne!(g_id, c_id);
        assert!(
            pool.get(g_id)
                .is_some_and(|c| c.scope == CutScope::Global && (c.rhs - 2.0).abs() < 1e-12)
        );
        assert!(pool.get(c_id).is_some_and(|c| {
            matches!(c.scope, CutScope::CutoffDependent { .. }) && (c.rhs - 1.0).abs() < 1e-12
        }));

        let g_weaker = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            3.0,
            "cmir",
        )));
        assert_eq!(g_weaker, g_id);
        assert!(
            pool.get(c_id)
                .is_some_and(|c| matches!(c.scope, CutScope::CutoffDependent { .. }))
        );
    }

    #[test]
    fn lp_retirement_preserves_cut_as_pooled_and_reactivates_on_vertex_return() {
        let mut pool = GlobalCutPool::default();
        let id = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.0,
            "cmir",
        )));
        pool.mark_in_lp(id, 1, false);
        assert!(matches!(
            pool.get(id).map(|c| c.location),
            Some(CutLocation::InLp { lp_row: 1, .. })
        ));

        pool.retire_from_lp(id, true);
        assert_eq!(pool.stats().lp_retired_to_pool, 1);
        assert!(matches!(
            pool.get(id).map(|c| c.location),
            Some(CutLocation::Pooled { pool_age: 0 })
        ));

        let non_viol = pool.separate(&[0.3, 0.3], None, 10);
        assert!(non_viol.is_empty());
        assert!(matches!(
            pool.get(id).map(|c| c.location),
            Some(CutLocation::Pooled { pool_age: 1 })
        ));

        let viol = pool.separate(&[0.8, 0.8], None, 10);
        assert_eq!(viol.len(), 1);
        assert_eq!(viol[0].0, id);
        assert!(matches!(
            pool.get(id).map(|c| c.location),
            Some(CutLocation::Pooled { pool_age: 0 })
        ));
        pool.mark_in_lp(id, 1, true);
        assert_eq!(pool.stats().pool_reentered, 1);
    }

    #[test]
    fn pool_enforces_cut_count_and_nnz_caps_evicting_dense_low_utility_first() {
        let policy = CutPolicy {
            limits: CutPoolLimits {
                max_cuts: 3,
                max_nnz: 10,
            },
            ..CutPolicy::default()
        };
        let mut pool = GlobalCutPool::new(0, policy);
        let sparse = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.0,
            "cmir",
        )));
        let dense = pool.insert(GlobalCut::global(make_cut(
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[1.0; 8],
            4.0,
            "gmi",
        )));
        let sparse2 = pool.insert(GlobalCut::global(make_cut(
            &[2, 3],
            &[1.0, 1.0],
            1.0,
            "cmir",
        )));
        assert!(pool.total_nnz() <= 10);
        assert!(pool.len() <= 3);
        assert!(pool.get(dense).is_none());
        assert!(pool.get(sparse).is_some());
        assert!(pool.get(sparse2).is_some());
        assert!(pool.stats().pool_evicted >= 1);
    }

    #[test]
    fn model_generation_change_resets_pool_even_with_equal_var_count() {
        let mut cache = RootCutCache::new(1, CutPolicy::default());
        let id = cache.pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.0,
            "cmir",
        )));
        cache.active.push(id);
        assert_eq!(cache.pool.len(), 1);
        cache.ensure_generation(2, 5);
        assert_eq!(cache.pool.model_generation(), 2);
        assert!(cache.pool.is_empty());
        assert_eq!(cache.active.row_cuts, []);
        assert_eq!(cache.active.orig_num_rows, 5);
    }

    #[test]
    fn degenerate_zero_slack_basic_cut_resets_age_and_is_not_retired() {
        let prob = MipProblem::new(
            "degen".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 1.0,
                    var_type: VarType::Binary,
                },
                Variable {
                    name: "x1".into(),
                    obj: -2.0,
                    lb: 0.0,
                    ub: 1.0,
                    var_type: VarType::Binary,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
            }],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 1.0);
        let sol = solve_lp(&lp, &LpConfig::default());
        let mut pool = GlobalCutPool::default();
        let mut active = ActiveCutTable {
            model_generation: 0,
            orig_num_rows: 1,
            row_cuts: Vec::new(),
        };
        let id_opt = pool.insert_lp_row(&lp, 1, "cmir", CutScope::Global, true);
        assert!(id_opt.is_some());
        if let Some(id) = id_opt {
            active.push(id);
            pool.update_lp_activity(&lp, &sol.basis, &sol.primal, &sol.row_duals, &active, true);
            assert!(!pool.should_retire_row(id, 1, true));
            pool.update_lp_activity(&lp, &sol.basis, &sol.primal, &sol.row_duals, &active, false);
            assert!(pool.should_retire_row(id, 1, false));
        }
    }

    #[test]
    fn insert_in_lp_never_aliases_existing_in_lp_or_tighter_pooled_cut() {
        let mut pool = GlobalCutPool::default();
        let c1 = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.0,
            "cmir",
        )));
        let c2 = pool.insert_in_lp(
            GlobalCut::global(make_cut(&[0, 1], &[1.0, 1.0], 1.05, "cmir")),
            1,
            true,
        );
        assert_ne!(c1, c2);
        assert!(matches!(
            pool.get(c1).map(|c| c.location),
            Some(CutLocation::Pooled { .. })
        ));
        assert!(matches!(
            pool.get(c2).map(|c| c.location),
            Some(CutLocation::InLp { lp_row: 1, .. })
        ));

        let c3 = pool.insert_in_lp(
            GlobalCut::global(make_cut(&[0, 1], &[1.0, 1.0], 1.05, "cmir")),
            2,
            true,
        );
        assert_ne!(c3, c2);
        assert_ne!(c3, c1);
        assert!(matches!(
            pool.get(c3).map(|c| c.location),
            Some(CutLocation::InLp { lp_row: 2, .. })
        ));
    }

    #[test]
    fn scope_promotion_requires_exact_implication() {
        let mut pool = GlobalCutPool::default();
        let narrow_opt = GlobalCut::try_certify(
            make_cut(&[0, 1], &[1.0, -1.0], 0.0, "gmi"),
            CutScope::CutoffDependent {
                cutoff_min_obj: 10.0,
            },
        );
        assert!(narrow_opt.is_some());
        let Some(narrow) = narrow_opt else {
            return;
        };
        let narrow_id = pool.insert(narrow);
        let global_approx =
            GlobalCut::global(make_cut(&[0, 1], &[1.0, -1.000_000_000_5], 0.0, "cmir"));
        let global_id = pool.insert(global_approx);
        assert_ne!(narrow_id, global_id);
        assert_eq!(
            pool.get(narrow_id).map(|e| e.scope),
            Some(CutScope::CutoffDependent {
                cutoff_min_obj: 10.0
            })
        );
        let hits =
            pool.separate_with_min_efficacy(&[10_000_000_005.0, 10_000_000_000.0], None, 1e-6, 10);
        assert!(
            hits.is_empty(),
            "approx scope promotion returned invalid cut: {hits:?}"
        );

        let mut pool_lp = GlobalCutPool::default();
        let lp_narrow_opt = GlobalCut::try_certify(
            make_cut(&[0, 1], &[1.0, -1.0], 0.0, "gmi"),
            CutScope::CutoffDependent {
                cutoff_min_obj: 10.0,
            },
        );
        assert!(lp_narrow_opt.is_some());
        let Some(lp_narrow) = lp_narrow_opt else {
            return;
        };
        let lp_narrow_id = pool_lp.insert(lp_narrow);
        let lp_global_id = pool_lp.insert_in_lp(
            GlobalCut::global(make_cut(&[0, 1], &[1.0, -1.000_000_000_5], 0.0, "cmir")),
            0,
            true,
        );
        assert_ne!(lp_narrow_id, lp_global_id);
        assert_eq!(
            pool_lp.get(lp_narrow_id).map(|e| e.scope),
            Some(CutScope::CutoffDependent {
                cutoff_min_obj: 10.0
            })
        );

        let exact_same_id = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, -1.0],
            0.0,
            "cmir",
        )));
        assert_eq!(exact_same_id, narrow_id);
        assert_eq!(pool.get(narrow_id).map(|e| e.scope), Some(CutScope::Global));
    }

    #[test]
    fn selected_pool_cut_id_survives_mixed_batch_eviction() {
        let mut policy = CutPolicy::default();
        policy.limits.max_cuts = 1;
        let mut pool = GlobalCutPool::new(0, policy);
        let id = pool.insert(GlobalCut::global(make_cut(&[0], &[1.0], 1.0, "cmir")));
        let selected = pool.separate(&[2.0, 2.0], None, 1);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].0, id);
        let _fresh_id = pool.insert_in_lp(
            GlobalCut::global(make_cut(&[1], &[1.0], 1.0, "cmir")),
            0,
            true,
        );
        assert!(pool.mark_in_lp(id, 1, true));
        assert!(matches!(
            pool.get(id).map(|e| e.location),
            Some(CutLocation::InLp { lp_row: 1, .. })
        ));

        let id2 = pool.insert(GlobalCut::global(make_cut(
            &[0, 1],
            &[1.0, 1.0],
            1.0,
            "cmir",
        )));
        let sel2 = pool.separate(&[2.0, 2.0], None, 1);
        assert_eq!(sel2.len(), 1);
        assert_eq!(sel2[0].0, id2);
        pool.clear_selected_pins();
        assert!(pool.get(id2).is_none());
    }

    #[test]
    fn batch_hysteresis_eviction_respects_caps_pins_protection_and_ordering() {
        let max_cuts = 64usize;
        let target_cuts = max_cuts - (max_cuts / 4);
        let policy = CutPolicy {
            limits: CutPoolLimits {
                max_cuts,
                max_nnz: 2_000_000,
            },
            ..CutPolicy::default()
        };
        let mut pool = GlobalCutPool::new(0, policy);

        let high_util_id = pool.insert(GlobalCut::global(make_cut(&[0], &[1.0], 1.0, "cmir")));
        let hit = pool.separate(&[2.0], None, 1);
        assert_eq!(hit.len(), 1);
        assert!(pool.mark_in_lp(high_util_id, 0, true));
        pool.retire_from_lp(high_util_id, true);

        let pinned_id = pool.insert(GlobalCut::global(make_cut(&[1], &[1.0], 1.0, "cmir")));
        let aged_ids: Vec<CutId> = (0..20)
            .map(|i| pool.insert(GlobalCut::global(make_cut(&[2 + i], &[1.0], 1.0, "cmir"))))
            .collect();

        let sel = pool.separate(&[0.0, 2.0], None, 1);
        assert_eq!(sel.len(), 1);
        assert_eq!(sel[0].0, pinned_id);

        let mut next_col = 22usize;
        while pool.len() < max_cuts {
            pool.insert(GlobalCut::global(make_cut(
                &[next_col],
                &[1.0],
                1.0,
                "cmir",
            )));
            next_col += 1;
        }
        assert_eq!(pool.len(), max_cuts);
        assert_eq!(pool.stats().pool_evicted, 0);

        let trigger_id = pool.insert(GlobalCut::global(make_cut(
            &[next_col],
            &[1.0],
            1.0,
            "cmir",
        )));
        next_col += 1;
        assert_eq!(pool.len(), target_cuts);
        assert_eq!(
            pool.stats().pool_evicted,
            (max_cuts + 1 - target_cuts) as u64
        );
        assert!(pool.get(trigger_id).is_some());
        assert!(pool.get(pinned_id).is_some());
        assert!(pool.get(high_util_id).is_some());
        for &id in &aged_ids[..17] {
            assert!(pool.get(id).is_none());
        }
        for &id in &aged_ids[17..] {
            assert!(pool.get(id).is_some());
        }

        let evicted_after_first_batch = pool.stats().pool_evicted;
        for _ in 0..(max_cuts - target_cuts) {
            pool.insert(GlobalCut::global(make_cut(
                &[next_col],
                &[1.0],
                1.0,
                "cmir",
            )));
            next_col += 1;
        }
        assert_eq!(pool.len(), max_cuts);
        assert_eq!(pool.stats().pool_evicted, evicted_after_first_batch);

        for _ in 0..1_000 {
            let id = pool.insert(GlobalCut::global(make_cut(
                &[next_col],
                &[1.0],
                1.0,
                "cmir",
            )));
            next_col += 1;
            assert!(pool.len() <= max_cuts);
            assert!(pool.get(id).is_some());
            assert!(pool.get(pinned_id).is_some());
        }
    }
}
