//! Read-only shadow cut pool (`PR-0`) for measuring cut reuse economics across root and tree
//! solves without altering live LP rows, bases, work budgets, or search paths.

use std::collections::BTreeMap;

use crate::budget::Timer;
use crate::cuts::{Cut, MIN_EFFICACY};
use crate::lp::{Basis, LpConfig, LpProblem, LpStatus, solve_lp_with_basis};
use crate::problem::ObjSense;
use crate::stats::{ShadowCutReport, ShadowDepthStats, ShadowFamilyStats};

pub const SHADOW_MAX_CUTS: usize = 16_384;
pub const SHADOW_MAX_NNZ: usize = 4_000_000;
const SHADOW_MAX_ISOLATED_PROBES: usize = 32;
const SHADOW_PROBE_TOP_K: usize = 16;
const SHADOW_PROBE_LP_ITERS: u64 = 2_000;
const CANDIDATE_LP_AGES: [u16; 4] = [2, 4, 8, 16];
const DEPTH_LABELS: [&str; 5] = [
    "root",
    "depth_1_2",
    "depth_3_6",
    "depth_7_12",
    "depth_13_plus",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowOrigin {
    Unselected,
    RetiredFromLp,
}

#[derive(Debug, Clone)]
struct ShadowCutEntry {
    cols: Vec<usize>,
    vals: Vec<f64>,
    rhs: f64,
    norm: f64,
    family: &'static str,
    origin: ShadowOrigin,
    stored_step: u64,
    violated_count: u64,
    first_reuse_dist: Option<u64>,
    sum_efficacy: f64,
}

#[derive(Debug, Clone, Default)]
struct DepthAcc {
    vertices_scanned: u64,
    vertices_with_viol: u64,
    total_viols: u64,
    sum_max_efficacy: f64,
}

#[derive(Debug, Clone, Default)]
struct FamilyArchive {
    stored: u64,
    reused_distinct: u64,
    total_viols: u64,
    sum_nnz: u64,
    sum_efficacy: f64,
}

#[derive(Debug, Clone, Default)]
struct ShadowAcc {
    cur_nnz: usize,
    peak_cuts: usize,
    peak_nnz: usize,
    step_counter: u64,
    stored_unselected: u64,
    stored_retired: u64,
    dedup_dropped: u64,
    cap_dropped: u64,
    model_resets: u64,
    vertices_scanned: u64,
    scan_nnz_touched: u64,
    scan_time_s: f64,
    depth_acc: [DepthAcc; 5],
    archived_families: BTreeMap<String, FamilyArchive>,
    archived_reuse_dists: Vec<u64>,
    archived_reused_total: u64,
    archived_reused_retired: u64,
    archived_reused_unselected: u64,
    archived_viol_counts: Vec<u64>,
    archived_stored_nnz: u64,
    archived_stored_cuts: u64,
    sim_lp_ages: Vec<u16>,
    sim_epoch_changes: [u64; 4],
    isolated_probes: u64,
    isolated_probes_with_gain: u64,
    isolated_probes_infeasible: u64,
    isolated_sum_gain: f64,
    isolated_max_gain: f64,
    isolated_sum_iters: u64,
    tree_obs_count: u64,
}

/// Opt-in shadow cut lifecycle observer. Never mutates live LP state or global work counters.
#[derive(Debug, Clone)]
pub struct ShadowCutPool {
    max_cuts: usize,
    max_nnz: usize,
    entries: Vec<ShadowCutEntry>,
    dedup: BTreeMap<u64, Vec<usize>>,
    acc: ShadowAcc,
}

impl Default for ShadowCutPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowCutPool {
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(SHADOW_MAX_CUTS, SHADOW_MAX_NNZ)
    }

    #[must_use]
    pub fn with_limits(max_cuts: usize, max_nnz: usize) -> Self {
        Self {
            max_cuts,
            max_nnz,
            entries: Vec::new(),
            dedup: BTreeMap::new(),
            acc: ShadowAcc::default(),
        }
    }

    #[must_use]
    pub const fn cur_nnz(&self) -> usize {
        self.acc.cur_nnz
    }

    /// Clears model-specific cuts after re-presolve replaces `reduced`, archiving prior stats.
    pub fn reset_for_new_model(&mut self) {
        self.archive_current_entries();
        self.entries.clear();
        self.dedup.clear();
        self.acc.cur_nnz = 0;
        self.acc.sim_lp_ages.clear();
        self.acc.model_resets += 1;
    }

    pub fn record_unselected(&mut self, candidates: &[Cut], selected_mask: &[bool]) {
        for (idx, cut) in candidates.iter().enumerate() {
            if !selected_mask.get(idx).copied().unwrap_or(false) {
                self.insert_cut(cut, ShadowOrigin::Unselected);
            }
        }
    }

    pub fn record_retired_row(&mut self, lp: &LpProblem, row: usize, family: &'static str) {
        if let Some(cut) = extract_normalized_row_cut(lp, row, family) {
            self.insert_cut(&cut, ShadowOrigin::RetiredFromLp);
        }
    }

    pub fn observe_root_vertex(
        &mut self,
        lp: &LpProblem,
        basis: &Basis,
        primal: &[f64],
        cur_min_obj: f64,
    ) {
        self.acc.step_counter += 1;
        let top_viol = self.scan_vertex(primal, 0);
        if !top_viol.is_empty()
            && self.acc.isolated_probes < SHADOW_MAX_ISOLATED_PROBES as u64
            && (self.acc.step_counter <= 8 || self.acc.step_counter.is_multiple_of(4))
        {
            self.run_isolated_probe(lp, (&lp.col_lb, &lp.col_ub), basis, cur_min_obj, &top_viol);
        }
    }

    /// Observes an optimal B&B tree node LP vertex without touching live state or global work.
    pub fn observe_tree_node(
        &mut self,
        lp: &LpProblem,
        node_bounds: (&[f64], &[f64]),
        basis: &Basis,
        primal: &[f64],
        depth: u32,
        node_min_obj: f64,
    ) {
        self.acc.step_counter += 1;
        self.acc.tree_obs_count += 1;
        let obs = self.acc.tree_obs_count;
        self.update_simulated_lp_ages(lp, basis);
        let scan = depth <= 6
            || obs <= 256
            || (obs <= 2_048 && obs.is_multiple_of(4))
            || obs.is_multiple_of(16);
        if !scan {
            return;
        }
        let bucket = match depth {
            0 => 0,
            1..=2 => 1,
            3..=6 => 2,
            7..=12 => 3,
            _ => 4,
        };
        let top_viol = self.scan_vertex(primal, bucket);
        let probe = (depth <= 6 && obs <= 32 && obs.is_multiple_of(2)) || obs.is_multiple_of(32);
        if !top_viol.is_empty()
            && self.acc.isolated_probes < SHADOW_MAX_ISOLATED_PROBES as u64
            && probe
        {
            self.run_isolated_probe(lp, node_bounds, basis, node_min_obj, &top_viol);
        }
    }

    #[must_use]
    pub fn into_report(mut self) -> ShadowCutReport {
        self.archive_current_entries();
        let a = &mut self.acc;
        let (cuts_80, cuts_95) = compute_concentration(&mut a.archived_viol_counts);
        let (p50, p90, dmax) = compute_quantiles(&mut a.archived_reuse_dists);
        ShadowCutReport {
            stored_unselected: a.stored_unselected,
            stored_retired: a.stored_retired,
            dedup_dropped: a.dedup_dropped,
            cap_dropped: a.cap_dropped,
            model_resets: a.model_resets,
            peak_cuts: a.peak_cuts,
            peak_nnz: a.peak_nnz,
            mean_density_nnz: ratio(a.archived_stored_nnz as f64, a.archived_stored_cuts),
            vertices_scanned: a.vertices_scanned,
            scan_nnz_touched: a.scan_nnz_touched,
            scan_time_s: a.scan_time_s,
            reused_distinct_total: a.archived_reused_total,
            reused_distinct_retired: a.archived_reused_retired,
            reused_distinct_unselected: a.archived_reused_unselected,
            cuts_for_80pct_viols: cuts_80,
            cuts_for_95pct_viols: cuts_95,
            reuse_dist_p50: p50,
            reuse_dist_p90: p90,
            reuse_dist_max: dmax,
            by_depth: build_depth_report(&a.depth_acc),
            by_family: build_family_report(std::mem::take(&mut a.archived_families)),
            simulated_epoch_changes: CANDIDATE_LP_AGES
                .iter()
                .enumerate()
                .map(|(i, age)| (format!("lp_age_{age}"), a.sim_epoch_changes[i]))
                .collect(),
            isolated_probes: a.isolated_probes,
            isolated_probes_with_gain: a.isolated_probes_with_gain,
            isolated_probes_infeasible: a.isolated_probes_infeasible,
            isolated_mean_bound_gain: ratio(a.isolated_sum_gain, a.isolated_probes),
            isolated_max_bound_gain: a.isolated_max_gain,
            isolated_mean_probe_iters: ratio(a.isolated_sum_iters as f64, a.isolated_probes),
        }
    }

    fn insert_cut(&mut self, cut: &Cut, origin: ShadowOrigin) {
        if cut.cols.is_empty() || cut.cols.len() != cut.vals.len() || cut.norm <= 1e-12 {
            return;
        }
        let (cols, vals) = canonical_sorted_cut(&cut.cols, &cut.vals);
        let key = quantized_cut_key(&cols, &vals);
        if let Some(bucket) = self.dedup.get(&key) {
            for &idx in bucket {
                let existing = &mut self.entries[idx];
                if cuts_coeff_match(&existing.cols, &existing.vals, &cols, &vals) {
                    if cut.rhs < existing.rhs - 1e-9 {
                        existing.rhs = cut.rhs;
                    }
                    if origin == ShadowOrigin::RetiredFromLp {
                        existing.origin = ShadowOrigin::RetiredFromLp;
                    }
                    self.acc.dedup_dropped += 1;
                    return;
                }
            }
        }
        let nnz = cols.len();
        if self.entries.len() >= self.max_cuts
            || self.acc.cur_nnz.saturating_add(nnz) > self.max_nnz
        {
            self.acc.cap_dropped += 1;
            return;
        }
        let id = self.entries.len();
        self.entries.push(ShadowCutEntry {
            cols,
            vals,
            rhs: cut.rhs,
            norm: cut.norm,
            family: if cut.family.is_empty() {
                "unknown"
            } else {
                cut.family
            },
            origin,
            stored_step: self.acc.step_counter,
            violated_count: 0,
            first_reuse_dist: None,
            sum_efficacy: 0.0,
        });
        self.dedup.entry(key).or_default().push(id);
        self.acc.cur_nnz += nnz;
        self.acc.peak_cuts = self.acc.peak_cuts.max(self.entries.len());
        self.acc.peak_nnz = self.acc.peak_nnz.max(self.acc.cur_nnz);
        match origin {
            ShadowOrigin::Unselected => self.acc.stored_unselected += 1,
            ShadowOrigin::RetiredFromLp => self.acc.stored_retired += 1,
        }
    }

    fn scan_vertex(&mut self, primal: &[f64], bucket: usize) -> Vec<(usize, f64)> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let t0 = Timer::start();
        let n = primal.len();
        let (mut viols, mut touched, mut max_eff) = (0u64, 0u64, 0.0_f64);
        let mut top: Vec<(usize, f64)> = Vec::new();

        for (idx, entry) in self.entries.iter_mut().enumerate() {
            touched = touched.saturating_add(entry.cols.len() as u64);
            let Some(eff) = eval_cut_efficacy(entry, primal, n) else {
                continue;
            };
            if eff >= MIN_EFFICACY {
                viols += 1;
                max_eff = max_eff.max(eff);
                entry.violated_count += 1;
                entry.sum_efficacy += eff;
                if entry.first_reuse_dist.is_none() {
                    entry.first_reuse_dist =
                        Some(self.acc.step_counter.saturating_sub(entry.stored_step));
                }
                top.push((idx, eff));
            }
        }
        self.acc.scan_time_s += t0.elapsed_s();
        self.acc.vertices_scanned += 1;
        self.acc.scan_nnz_touched = self.acc.scan_nnz_touched.saturating_add(touched);

        let d = &mut self.acc.depth_acc[bucket];
        d.vertices_scanned += 1;
        if viols > 0 {
            d.vertices_with_viol += 1;
            d.total_viols += viols;
            d.sum_max_efficacy += max_eff;
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top.truncate(SHADOW_PROBE_TOP_K);
        top
    }

    fn update_simulated_lp_ages(&mut self, lp: &LpProblem, basis: &Basis) {
        let orig_rows = lp
            .orig_row_map
            .iter()
            .position(Option::is_none)
            .unwrap_or(lp.num_rows);
        let num_cuts = lp.num_rows.saturating_sub(orig_rows);
        if num_cuts == 0 || basis.var_status.len() != lp.num_cols + lp.num_rows {
            return;
        }
        if self.acc.sim_lp_ages.len() != num_cuts {
            self.acc.sim_lp_ages = vec![0; num_cuts];
        }
        let n = lp.num_cols;
        let mut counts = [0usize; 4];
        for (idx, age) in self.acc.sim_lp_ages.iter_mut().enumerate() {
            if basis.var_status[n + orig_rows + idx].is_basic() {
                *age = age.saturating_add(1);
            } else {
                *age = 0;
            }
            for (c_idx, &lim) in CANDIDATE_LP_AGES.iter().enumerate() {
                counts[c_idx] += usize::from(*age >= lim);
            }
        }
        let threshold = (num_cuts / 4).max(16).min(num_cuts);
        for (c_idx, &cnt) in counts.iter().enumerate() {
            self.acc.sim_epoch_changes[c_idx] += u64::from(cnt >= threshold);
        }
    }

    fn run_isolated_probe(
        &mut self,
        lp: &LpProblem,
        node_bounds: (&[f64], &[f64]),
        basis: &Basis,
        base_min_obj: f64,
        top_viol: &[(usize, f64)],
    ) {
        if !base_min_obj.is_finite() || top_viol.is_empty() {
            return;
        }
        let mut probe_work = 0u64;
        let _isolate = crate::work::WorkCollect::new(&mut probe_work);

        let mut probe_lp = lp.clone();
        probe_lp.col_lb.copy_from_slice(node_bounds.0);
        probe_lp.col_ub.copy_from_slice(node_bounds.1);
        let batch: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = top_viol
            .iter()
            .map(|&(idx, _)| {
                let e = &self.entries[idx];
                (e.cols.clone(), e.vals.clone(), f64::NEG_INFINITY, e.rhs)
            })
            .collect();
        let added = probe_lp.add_rows_batch(&batch);
        if added == 0 {
            return;
        }
        let mut probe_basis = basis.clone();
        probe_basis.extend_for_new_rows(probe_lp.num_cols, added);
        let cfg = LpConfig {
            max_iters: SHADOW_PROBE_LP_ITERS,
            time_limit_s: 0.25,
            seed: 42u64.wrapping_add(self.acc.isolated_probes),
            ..LpConfig::default()
        };
        let sol = solve_lp_with_basis(&probe_lp, &probe_basis, &cfg);
        self.acc.isolated_probes += 1;
        self.acc.isolated_sum_iters = self.acc.isolated_sum_iters.saturating_add(sol.iters);
        match sol.status {
            LpStatus::Infeasible => {
                self.acc.isolated_probes_infeasible += 1;
                self.acc.isolated_probes_with_gain += 1;
            }
            LpStatus::Optimal => {
                let probe_min = match probe_lp.orig_sense {
                    ObjSense::Minimize => sol.obj_value,
                    ObjSense::Maximize => -sol.obj_value,
                };
                let gain = (probe_min - base_min_obj).max(0.0);
                if gain > 1e-6 * (1.0 + base_min_obj.abs()) {
                    self.acc.isolated_probes_with_gain += 1;
                    self.acc.isolated_sum_gain += gain;
                    self.acc.isolated_max_gain = self.acc.isolated_max_gain.max(gain);
                }
            }
            _ => {}
        }
    }

    fn archive_current_entries(&mut self) {
        let a = &mut self.acc;
        for e in &self.entries {
            a.archived_stored_cuts += 1;
            a.archived_stored_nnz = a.archived_stored_nnz.saturating_add(e.cols.len() as u64);
            let fam = a.archived_families.entry(e.family.to_string()).or_default();
            fam.stored += 1;
            fam.sum_nnz = fam.sum_nnz.saturating_add(e.cols.len() as u64);
            if e.violated_count > 0 {
                fam.reused_distinct += 1;
                fam.total_viols += e.violated_count;
                fam.sum_efficacy += e.sum_efficacy;
                a.archived_reused_total += 1;
                match e.origin {
                    ShadowOrigin::RetiredFromLp => a.archived_reused_retired += 1,
                    ShadowOrigin::Unselected => a.archived_reused_unselected += 1,
                }
                if let Some(d) = e.first_reuse_dist {
                    a.archived_reuse_dists.push(d);
                }
                a.archived_viol_counts.push(e.violated_count);
            }
        }
    }
}

fn ratio(num: f64, denom: u64) -> f64 {
    if denom > 0 { num / (denom as f64) } else { 0.0 }
}

fn eval_cut_efficacy(entry: &ShadowCutEntry, primal: &[f64], n: usize) -> Option<f64> {
    let mut lhs = 0.0_f64;
    for (&c, &v) in entry.cols.iter().zip(entry.vals.iter()) {
        if c >= n {
            return None;
        }
        lhs += v * primal[c];
    }
    Some((lhs - entry.rhs) / entry.norm)
}

fn extract_normalized_row_cut(lp: &LpProblem, row: usize, family: &'static str) -> Option<Cut> {
    if row >= lp.num_rows || !lp.row_rhs[row].is_finite() {
        return None;
    }
    let (start, end) = (lp.row_starts[row], lp.row_starts[row + 1]);
    let mut pairs: Vec<(usize, f64)> = lp.row_cols[start..end]
        .iter()
        .copied()
        .zip(lp.row_vals[start..end].iter().copied())
        .filter(|&(_, v)| v != 0.0 && v.is_finite())
        .collect();
    if pairs.is_empty() {
        return None;
    }
    pairs.sort_unstable_by_key(|&(c, _)| c);
    let max_abs = pairs.iter().map(|&(_, v)| v.abs()).fold(0.0_f64, f64::max);
    if max_abs <= 1e-12 {
        return None;
    }
    let inv = 1.0 / max_abs;
    let mut cols = Vec::with_capacity(pairs.len());
    let mut vals = Vec::with_capacity(pairs.len());
    let mut norm_sq = 0.0_f64;
    for (c, v) in pairs {
        let sv = v * inv;
        cols.push(c);
        vals.push(sv);
        norm_sq += sv * sv;
    }
    let norm = norm_sq.sqrt();
    (norm > 1e-12).then_some(Cut {
        cols,
        vals,
        rhs: lp.row_rhs[row] * inv,
        efficacy: 0.0,
        norm,
        family,
    })
}

fn build_depth_report(depth_acc: &[DepthAcc; 5]) -> BTreeMap<String, ShadowDepthStats> {
    depth_acc
        .iter()
        .enumerate()
        .filter(|(_, acc)| acc.vertices_scanned > 0)
        .map(|(i, acc)| {
            (
                DEPTH_LABELS[i].to_string(),
                ShadowDepthStats {
                    vertices_scanned: acc.vertices_scanned,
                    vertices_with_viol: acc.vertices_with_viol,
                    total_viols: acc.total_viols,
                    mean_max_efficacy: ratio(acc.sum_max_efficacy, acc.vertices_with_viol),
                },
            )
        })
        .collect()
}

fn build_family_report(
    archived: BTreeMap<String, FamilyArchive>,
) -> BTreeMap<String, ShadowFamilyStats> {
    archived
        .into_iter()
        .map(|(name, fam)| {
            (
                name,
                ShadowFamilyStats {
                    stored: fam.stored,
                    reused_distinct: fam.reused_distinct,
                    total_viols: fam.total_viols,
                    mean_nnz: ratio(fam.sum_nnz as f64, fam.stored),
                    mean_efficacy: ratio(fam.sum_efficacy, fam.total_viols),
                },
            )
        })
        .collect()
}

fn canonical_sorted_cut(cols: &[usize], vals: &[f64]) -> (Vec<usize>, Vec<f64>) {
    if cols.windows(2).all(|w| w[0] < w[1]) {
        return (cols.to_vec(), vals.to_vec());
    }
    let mut pairs: Vec<(usize, f64)> = cols.iter().copied().zip(vals.iter().copied()).collect();
    pairs.sort_unstable_by_key(|&(c, _)| c);
    pairs.into_iter().unzip()
}

fn quantized_cut_key(cols: &[usize], vals: &[f64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (cols.len() as u64);
    for (&c, &v) in cols.iter().zip(vals.iter()) {
        let q = (v * 1e6).round() as i64;
        h ^= (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ (q as u64);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn cuts_coeff_match(c1: &[usize], v1: &[f64], c2: &[usize], v2: &[f64]) -> bool {
    c1 == c2
        && v1
            .iter()
            .zip(v2.iter())
            .all(|(&a, &b)| (a - b).abs() <= 1e-8 * (1.0 + a.abs().max(b.abs())))
}

fn compute_concentration(counts: &mut [u64]) -> (usize, usize) {
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return (0, 0);
    }
    let (mut running, mut k80, mut k95) = (0u64, 0usize, 0usize);
    for (idx, &c) in counts.iter().enumerate() {
        running += c;
        if k80 == 0 && running * 100 >= total * 80 {
            k80 = idx + 1;
        }
        if k95 == 0 && running * 100 >= total * 95 {
            k95 = idx + 1;
            break;
        }
    }
    (k80, k95)
}

fn compute_quantiles(dists: &mut [u64]) -> (Option<u64>, Option<u64>, Option<u64>) {
    if dists.is_empty() {
        return (None, None, None);
    }
    dists.sort_unstable();
    let n = dists.len();
    (
        Some(dists[(n - 1) / 2]),
        Some(dists[((n - 1) * 9) / 10]),
        Some(dists[n - 1]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn shadow_pool_enforces_nnz_cap_and_tracks_reuse_distance() {
        let mut pool = ShadowCutPool::with_limits(10, 5);
        let c1 = Cut {
            cols: vec![0, 1],
            vals: vec![1.0, 1.0],
            rhs: 1.0,
            efficacy: 0.2,
            norm: 2.0_f64.sqrt(),
            family: "cmir",
        };
        let c2 = Cut {
            cols: vec![0, 1, 2],
            vals: vec![1.0, 1.0, 1.0],
            rhs: 2.0,
            efficacy: 0.3,
            norm: 3.0_f64.sqrt(),
            family: "gmi",
        };
        let c3 = Cut {
            cols: vec![0, 1],
            vals: vec![1.0, 1.0],
            rhs: 0.9,
            efficacy: 0.3,
            norm: 2.0_f64.sqrt(),
            family: "cmir",
        };
        let c4 = Cut {
            cols: vec![1, 2],
            vals: vec![1.0, 1.0],
            rhs: 1.0,
            efficacy: 0.1,
            norm: 2.0_f64.sqrt(),
            family: "clique",
        };
        pool.record_unselected(&[c1, c2, c3, c4], &[false, false, false, false]);
        assert_eq!(pool.entries.len(), 2);
        assert_eq!(pool.cur_nnz(), 5);

        pool.acc.step_counter = 1;
        assert_eq!(pool.scan_vertex(&[0.2, 0.2, 0.2], 0).len(), 0);
        pool.acc.step_counter = 3;
        let viol = pool.scan_vertex(&[0.8, 0.8, 0.0], 1);
        assert_eq!(viol.len(), 1);
        let rep = pool.into_report();
        assert_eq!(rep.stored_unselected, 2);
        assert_eq!(rep.dedup_dropped, 1);
        assert_eq!(rep.cap_dropped, 1);
        assert_eq!(rep.reused_distinct_total, 1);
        assert_eq!(rep.reuse_dist_p50, Some(3));
        assert_eq!(
            rep.by_depth.get("depth_1_2").map(|d| d.total_viols),
            Some(1)
        );
    }

    #[test]
    fn shadow_cut_pool_flag_preserves_bit_identical_deterministic_solve() {
        let vars: Vec<Variable> = (0..10)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(f64::from(j % 5) + 3.0),
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "k1".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 7.0,
                cols: (0..6).map(ColIdx).collect(),
                vals: vec![3.0, 3.0, 2.0, 2.0, 2.0, 2.0],
            },
            ConstraintRow {
                name: "k2".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 7.0,
                cols: (4..10).map(ColIdx).collect(),
                vals: vec![3.0, 3.0, 2.0, 2.0, 2.0, 2.0],
            },
            ConstraintRow {
                name: "k3".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: vec![0, 2, 4, 6, 8].into_iter().map(ColIdx).collect(),
                vals: vec![2.0, 2.0, 2.0, 2.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "shadow_bit_ident".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let cfg_off = SolveConfig {
            deterministic: true,
            seed: 42,
            shadow_cut_pool: false,
            ..SolveConfig::default()
        };
        let cfg_on = SolveConfig {
            shadow_cut_pool: true,
            ..cfg_off.clone()
        };
        let out_off = solve_mip(&prob, &cfg_off);
        let out_on = solve_mip(&prob, &cfg_on);

        assert_eq!(out_off.stats.status, out_on.stats.status);
        assert_eq!(out_off.stats.nodes, out_on.stats.nodes);
        assert_eq!(out_off.stats.lp_iters, out_on.stats.lp_iters);
        assert_eq!(out_off.stats.work_units, out_on.stats.work_units);
        assert_eq!(out_off.stats.cuts_applied, out_on.stats.cuts_applied);
        assert_eq!(
            out_off.stats.primal_bound.map(f64::to_bits),
            out_on.stats.primal_bound.map(f64::to_bits)
        );
        assert_eq!(
            out_off.stats.dual_bound.map(f64::to_bits),
            out_on.stats.dual_bound.map(f64::to_bits)
        );
        assert!(out_off.stats.telemetry.shadow_cuts.is_none());
        assert!(out_on.stats.telemetry.shadow_cuts.is_some());
    }
}
