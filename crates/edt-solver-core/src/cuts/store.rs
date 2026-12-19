use crate::cuts::{ActiveCutTable, Cut, MIN_EFFICACY};
use crate::index::NodeId;
use crate::lp::{Basis, LpProblem};
use crate::stats::CutPoolTelemetry;
use std::collections::BTreeMap;

/// Stable identifier of a cut stored in [`GlobalCutPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CutId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CutScope {
    /// Valid for every integer-feasible solution of the current reduced model.
    Global,
    /// Valid for every integer-feasible solution with minimization objective `< cutoff_min_obj`.
    CutoffDependent { cutoff_min_obj: f64 },
    /// Valid only inside the subtree rooted at the given B&B node.
    Local(NodeId),
}

impl CutScope {
    #[inline]
    #[must_use]
    pub const fn is_global_repository_eligible(self) -> bool {
        !matches!(self, Self::Local(_))
    }

    #[inline]
    #[must_use]
    pub fn is_valid_for_cutoff(self, cur_inc_min_obj: Option<f64>) -> bool {
        match self {
            Self::Global => true,
            Self::CutoffDependent { cutoff_min_obj } => {
                cur_inc_min_obj.is_some_and(|inc| inc <= cutoff_min_obj + 1e-9)
            }
            Self::Local(_) => false,
        }
    }

    #[inline]
    fn covers(self, other: Self) -> bool {
        match (self, other) {
            (Self::Global, _) => true,
            (
                Self::CutoffDependent { cutoff_min_obj: a },
                Self::CutoffDependent { cutoff_min_obj: b },
            ) => a >= b - 1e-9,
            _ => false,
        }
    }
}

/// Certified globally insertable cut (never [`CutScope::Local`]).
#[derive(Debug, Clone)]
pub struct GlobalCut {
    cut: Cut,
    scope: CutScope,
}

impl GlobalCut {
    #[must_use]
    pub fn try_certify(cut: Cut, scope: CutScope) -> Option<Self> {
        if !scope.is_global_repository_eligible() {
            return None;
        }
        Some(Self { cut, scope })
    }

    #[must_use]
    pub const fn global(cut: Cut) -> Self {
        Self {
            cut,
            scope: CutScope::Global,
        }
    }

    #[must_use]
    pub fn into_parts(self) -> (Cut, CutScope) {
        (self.cut, self.scope)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutLocation {
    Pooled { pool_age: u16 },
    InLp { lp_row: usize, lp_age: u16 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CutPoolLimits {
    pub max_cuts: usize,
    pub max_nnz: usize,
}

impl Default for CutPoolLimits {
    fn default() -> Self {
        Self {
            max_cuts: 8_192,
            max_nnz: 2_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutPolicy {
    pub root_lp_age_limit: u16,
    pub pool_age_limit: u16,
    pub limits: CutPoolLimits,
    pub degenerate_slack_tol: f64,
    pub min_reactivate_efficacy: f64,
}

impl Default for CutPolicy {
    fn default() -> Self {
        Self {
            root_lp_age_limit: 2,
            pool_age_limit: 20,
            limits: CutPoolLimits::default(),
            degenerate_slack_tol: 1e-6,
            min_reactivate_efficacy: MIN_EFFICACY,
        }
    }
}

type CutBucketKey = (usize, u64);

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
    pub active_solves: u32,
    pub reactivations: u32,
    pub dual_contrib: f64,
    pub last_slack: f64,
    pub last_dual: f64,
    bucket_key: CutBucketKey,
}

impl StoredCut {
    #[inline]
    fn utility_per_nnz(&self) -> f64 {
        let util = self.dual_contrib
            + f64::from(self.active_solves) * 0.1
            + f64::from(self.reactivations) * 0.25;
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
    total_nnz: usize,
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
            total_nnz: 0,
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
        self.total_nnz = 0;
    }

    pub fn insert(&mut self, global_cut: GlobalCut) -> CutId {
        let (cut, scope) = global_cut.into_parts();
        let norm = if cut.norm > 1e-12 {
            cut.norm
        } else {
            cut.vals.iter().map(|v| v * v).sum::<f64>().sqrt()
        };
        let key = bucket_key(&cut.cols, &cut.vals, norm);
        let new_norm_rhs = cut.rhs / norm.max(1e-12);

        if let Some(bucket) = self.buckets.get(&key) {
            for &existing_id in bucket {
                let Some(existing) = self.cuts.get_mut(&existing_id) else {
                    continue;
                };
                if !exact_coeffs_match(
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
                    existing.scope = merge_more_general_scope(existing.scope, scope);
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

        let id = CutId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        let nnz = cut.cols.len();
        self.total_nnz += nnz;
        self.stats.pool_inserted += 1;
        self.stats.pool_peak_nnz = self.stats.pool_peak_nnz.max(self.total_nnz);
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
                location: CutLocation::Pooled { pool_age: 0 },
                active_solves: 0,
                reactivations: 0,
                dual_contrib: 0.0,
                last_slack: 0.0,
                last_dual: 0.0,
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
        let id = self.insert(gcut);
        self.mark_in_lp(id, row, false);
        Some(id)
    }

    pub fn mark_in_lp(&mut self, id: CutId, lp_row: usize, is_reentry: bool) {
        if let Some(entry) = self.cuts.get_mut(&id) {
            entry.location = CutLocation::InLp { lp_row, lp_age: 0 };
            if is_reentry {
                entry.reactivations = entry.reactivations.saturating_add(1);
                self.stats.pool_reentered += 1;
            }
        }
    }

    pub fn retire_from_lp(&mut self, id: CutId, retain_in_pool: bool) {
        if !retain_in_pool {
            self.remove_entry(id);
            return;
        }
        if let Some(entry) = self.cuts.get_mut(&id) {
            entry.location = CutLocation::Pooled { pool_age: 0 };
            self.stats.lp_retired_to_pool += 1;
        }
        self.enforce_limits(None);
    }

    pub fn update_lp_activity(
        &mut self,
        lp: &LpProblem,
        basis: &Basis,
        primal: &[f64],
        row_duals: &[f64],
        active: &ActiveCutTable,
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
            let is_tight =
                !is_basic || slack <= self.policy.degenerate_slack_tol || dual_abs > 1e-9;

            if let Some(entry) = self.cuts.get_mut(&id) {
                entry.last_slack = slack;
                entry.last_dual = dual_abs;
                let prev_lp_age = match entry.location {
                    CutLocation::InLp { lp_age, .. } => lp_age,
                    CutLocation::Pooled { .. } => 0,
                };
                if is_tight {
                    entry.active_solves = entry.active_solves.saturating_add(1);
                    entry.dual_contrib += dual_abs;
                    entry.location = CutLocation::InLp {
                        lp_row: r,
                        lp_age: 0,
                    };
                } else {
                    entry.location = CutLocation::InLp {
                        lp_row: r,
                        lp_age: prev_lp_age.saturating_add(1),
                    };
                }
            }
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
        if protect_degenerate && entry.last_slack <= self.policy.degenerate_slack_tol {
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

    /// Scans `Pooled` cuts against `primal`, evicts expired entries, and returns up to `max_out`
    /// violated cuts ordered by `(efficacy desc, id asc)`.
    pub fn separate(
        &mut self,
        primal: &[f64],
        cur_inc_min_obj: Option<f64>,
        max_out: usize,
    ) -> Vec<(CutId, Cut)> {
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
            if eff >= self.policy.min_reactivate_efficacy {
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
        violated
            .into_iter()
            .filter_map(|(id, eff)| {
                let e = self.cuts.get(&id)?;
                Some((
                    id,
                    Cut {
                        cols: e.cols.clone(),
                        vals: e.vals.clone(),
                        rhs: e.rhs,
                        efficacy: eff,
                        norm: e.norm,
                        family: e.family,
                    },
                ))
            })
            .collect()
    }

    fn enforce_limits(&mut self, protect_id: Option<CutId>) {
        if self.cuts.len() <= self.policy.limits.max_cuts
            && self.total_nnz <= self.policy.limits.max_nnz
        {
            return;
        }
        let mut candidates: Vec<(u16, f64, usize, CutId)> = self
            .cuts
            .values()
            .filter_map(|e| {
                if protect_id == Some(e.id) {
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
            if self.cuts.len() <= self.policy.limits.max_cuts
                && self.total_nnz <= self.policy.limits.max_nnz
            {
                break;
            }
            if self.remove_entry(id) {
                self.stats.pool_evicted += 1;
            }
        }
    }

    fn remove_entry(&mut self, id: CutId) -> bool {
        let Some(removed) = self.cuts.remove(&id) else {
            return false;
        };
        self.total_nnz = self.total_nnz.saturating_sub(removed.cols.len());
        if let Some(bucket) = self.buckets.get_mut(&removed.bucket_key) {
            bucket.retain(|&x| x != id);
            if bucket.is_empty() {
                self.buckets.remove(&removed.bucket_key);
            }
        }
        true
    }
}

fn bucket_key(cols: &[usize], vals: &[f64], norm: f64) -> CutBucketKey {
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

fn exact_coeffs_match(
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

fn merge_more_general_scope(a: CutScope, b: CutScope) -> CutScope {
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

fn row_le_slack(lp: &LpProblem, row: usize, primal: &[f64]) -> f64 {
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
    use crate::index::ColIdx;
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
        let id_opt = pool.insert_lp_row(&lp, 1, "cmir", CutScope::Global);
        assert!(id_opt.is_some());
        if let Some(id) = id_opt {
            active.push(id);
            pool.update_lp_activity(&lp, &sol.basis, &sol.primal, &sol.row_duals, &active);
            assert!(!pool.should_retire_row(id, 1, true));
        }
    }
}
