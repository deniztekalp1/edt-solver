//! Batched sparse primal heuristic (Feasibility Jump) with optional Apple Metal (`wgpu`) backend.
//!
//! Shares the immutable [`Arc<ScaledLpModel>`] sparse CSR/CSC representation from [`crate::lp`]
//! with zero matrix recomputation and validates every GPU or CPU candidate on the CPU through
//! [`PresolveMap::unmap_solution`] and [`verify_original_solution`] before accepting an incumbent.

mod cpu_fj;
mod cpu_ops;
mod integrate;
#[cfg(feature = "gpu")]
mod metal_fj;

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::budget::Timer;
use crate::gpu::cpu_fj::run_cpu_reference_batch;
pub(crate) use crate::gpu::integrate::{GpuPreSearch, apply_gpu_post_search, run_gpu_pre_search};
pub use crate::gpu::integrate::{GpuPrimalResult, merge_gpu_incumbent, run_gpu_primal_epoch};
use crate::lp::ScaledLpModel;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::heuristics::verify_original_solution;

pub(crate) const NO_BOUND_LO: f32 = -1.0e30_f32;
pub(crate) const NO_BOUND_HI: f32 = 1.0e30_f32;
pub(crate) const NO_BOUND_LO_CHECK: f32 = -1.0e29_f32;
pub(crate) const NO_BOUND_HI_CHECK: f32 = 1.0e29_f32;
const FINITE_BOUND_CAP: f64 = 1.0e28_f64;
pub(crate) const FEAS_TOL_F32: f32 = 1.0e-5_f32;
pub(crate) const MAX_CANDIDATE_READBACK: usize = 32;

/// Execution backend selection for batched primal search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuBackend {
    /// Use the Metal/WebGPU device when compiled with `--features gpu` and an adapter exists;
    /// otherwise fall back transparently to [`GpuBackend::CpuReference`].
    Auto,
    /// Request the Metal/WebGPU compute backend (falls back to CPU if unavailable).
    MetalGpu,
    /// Deterministic single-threaded CPU reference executing the exact WGSL update rule.
    CpuReference,
}

/// Configuration for [`run_batched_primal_search`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GpuPrimalConfig {
    pub trajectories: u32,
    pub steps: u32,
    pub seed: u64,
    pub backend: GpuBackend,
}

impl Default for GpuPrimalConfig {
    fn default() -> Self {
        Self {
            trajectories: 256,
            steps: 120,
            seed: 42,
            backend: GpuBackend::Auto,
        }
    }
}

/// Telemetry and timing breakdown from a batched primal search run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPrimalReport {
    pub adapter_name: String,
    pub backend_used: GpuBackend,
    pub trajectories_run: u32,
    pub steps_per_trajectory: u32,
    pub feasible_trajectories: u32,
    pub verified_incumbents: u32,
    #[serde(default)]
    pub distinct_verified_solutions: u32,
    pub best_verified_obj: Option<f64>,
    pub upload_s: f64,
    pub kernel_s: f64,
    pub readback_s: f64,
    pub verify_s: f64,
    pub total_s: f64,
    pub traj_steps_per_sec: f64,
}

/// Full result returned by [`run_batched_primal_search`].
#[derive(Debug, Clone)]
pub struct GpuPrimalOutput {
    pub report: GpuPrimalReport,
    /// Best CPU-verified original-space solution `(orig_obj, orig_values)` if any passed
    /// [`verify_original_solution`].
    pub best_solution: Option<(f64, Vec<f64>)>,
}

/// Device-ready contiguous `f32`/`u32` sparse CSR/CSC representation built from [`ScaledLpModel`].
///
/// Uses exact power-of-two row equilibration `R * A` from [`ScaledLpModel`] while keeping
/// structural variables `x` in their natural unscaled `{0, 1}` / integer domain.
#[derive(Debug, Clone)]
pub struct BatchedPrimalModel {
    pub scaled_model: Arc<ScaledLpModel>,
    pub num_cols: u32,
    pub num_rows: u32,
    pub nnz: u32,
    pub row_starts: Vec<u32>,
    pub row_cols: Vec<u32>,
    pub row_vals: Vec<f32>,
    pub col_starts: Vec<u32>,
    pub col_rows: Vec<u32>,
    pub col_vals: Vec<f32>,
    pub row_lhs: Vec<f32>,
    pub row_rhs: Vec<f32>,
    pub col_lb: Vec<f32>,
    pub col_ub: Vec<f32>,
    pub obj: Vec<f32>,
    /// Variable kind per column: `0` fixed, `1` binary, `2` integer, `3` continuous.
    pub is_bin: Vec<u32>,
    /// Non-fixed column indices with nonzero objective (`|obj[j]| > 1e-9`) for fast polish/kicks.
    pub obj_cols: Vec<u32>,
    /// Scale factor `1 / mean(|obj_j|)` so objective terms in repair/kick scores are scale-invariant.
    pub inv_obj_scale: f32,
}

impl BatchedPrimalModel {
    /// Builds a GPU-ready [`BatchedPrimalModel`] directly from a shared [`Arc<ScaledLpModel>`]
    /// and its corresponding presolved [`MipProblem`].
    #[must_use]
    pub fn from_scaled_model(scaled: Arc<ScaledLpModel>, reduced: &MipProblem) -> Self {
        let n = scaled.num_cols();
        let m = scaled.num_rows();
        let nnz = scaled.nnz();
        let col_scale = scaled.col_scale();

        let row_starts: Vec<u32> = scaled.row_starts().iter().map(|&p| p as u32).collect();
        let row_cols: Vec<u32> = scaled.row_cols().iter().map(|&c| c as u32).collect();
        let mut row_vals = Vec::with_capacity(nnz);
        for (&c, &v) in scaled.row_cols().iter().zip(scaled.row_vals().iter()) {
            let cs = col_scale.get(c).copied().unwrap_or(1.0);
            row_vals.push((v / cs) as f32);
        }

        let col_starts: Vec<u32> = scaled.col_starts().iter().map(|&p| p as u32).collect();
        let col_rows: Vec<u32> = scaled.col_rows().iter().map(|&r| r as u32).collect();
        let mut col_vals = Vec::with_capacity(nnz);
        for (c, &cs) in col_scale.iter().enumerate() {
            let start = scaled.col_starts()[c];
            let end = scaled.col_starts()[c + 1];
            for &v in &scaled.col_vals()[start..end] {
                col_vals.push((v / cs) as f32);
            }
        }

        let row_lhs = scaled
            .scaled_row_lhs()
            .iter()
            .map(|&v| encode_lo_bound(v))
            .collect();
        let row_rhs = scaled
            .scaled_row_rhs()
            .iter()
            .map(|&v| encode_hi_bound(v))
            .collect();
        let col_lb = scaled
            .orig_col_lb()
            .iter()
            .map(|&v| encode_lo_bound(v))
            .collect();
        let col_ub = scaled
            .orig_col_ub()
            .iter()
            .map(|&v| encode_hi_bound(v))
            .collect();
        let obj: Vec<f32> = scaled
            .orig_obj()
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    v.clamp(-FINITE_BOUND_CAP, FINITE_BOUND_CAP) as f32
                } else {
                    0.0_f32
                }
            })
            .collect();

        let is_bin = classify_columns(&scaled, reduced);
        let mut obj_cols = Vec::new();
        let mut obj_abs_sum = 0.0_f64;
        for j in 0..n {
            if is_bin[j] != 0 && obj[j].abs() > 1.0e-9_f32 {
                obj_cols.push(j as u32);
                obj_abs_sum += f64::from(obj[j].abs());
            }
        }
        let inv_obj_scale = if obj_cols.is_empty() {
            1.0_f32
        } else {
            let mean = (obj_abs_sum / (obj_cols.len() as f64)).max(1.0e-6);
            (1.0 / mean).clamp(1.0e-9, 1.0e6) as f32
        };

        Self {
            scaled_model: scaled,
            num_cols: n as u32,
            num_rows: m as u32,
            nnz: nnz as u32,
            row_starts,
            row_cols,
            row_vals,
            col_starts,
            col_rows,
            col_vals,
            row_lhs,
            row_rhs,
            col_lb,
            col_ub,
            obj,
            is_bin,
            obj_cols,
            inv_obj_scale,
        }
    }
}

fn classify_columns(scaled: &ScaledLpModel, reduced: &MipProblem) -> Vec<u32> {
    let n = scaled.num_cols();
    let mut is_bin = Vec::with_capacity(n);
    for j in 0..n {
        let lb = scaled.orig_col_lb()[j];
        let ub = scaled.orig_col_ub()[j];
        let kind = if lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= 1e-6 {
            0_u32
        } else {
            match reduced
                .vars
                .get(j)
                .map_or(VarType::Continuous, |v| v.var_type)
            {
                VarType::Binary => 1_u32,
                VarType::Integer
                    if lb.is_finite()
                        && ub.is_finite()
                        && lb.abs() <= 1e-6
                        && (ub - 1.0).abs() <= 1e-6 =>
                {
                    1_u32
                }
                VarType::Integer => 2_u32,
                VarType::Continuous => 3_u32,
            }
        };
        is_bin.push(kind);
    }
    is_bin
}

#[derive(Debug, Clone)]
pub(crate) struct TrajectorySummary {
    pub tid: u32,
    pub best_viol_count: u32,
    pub best_viol_sum: f32,
    pub best_obj: f32,
    #[allow(dead_code)]
    pub final_viol_count: u32,
    #[allow(dead_code)]
    pub has_snapshot: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RawBatchOutput {
    pub adapter_name: String,
    pub backend_used: GpuBackend,
    pub summaries: Vec<TrajectorySummary>,
    pub candidates: Vec<(u32, Vec<f32>)>,
    pub upload_s: f64,
    pub kernel_s: f64,
    pub readback_s: f64,
}

/// Runs batched primal Feasibility Jump on either Apple Metal GPU or the CPU reference backend,
/// unmapping and validating every candidate strictly through [`verify_original_solution`].
#[must_use]
pub fn run_batched_primal_search(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    scaled_model: Arc<ScaledLpModel>,
    lp_hint: Option<&[f64]>,
    config: GpuPrimalConfig,
) -> GpuPrimalOutput {
    let total_timer = Timer::start();
    let model = BatchedPrimalModel::from_scaled_model(scaled_model, reduced);
    let hint_f32: Option<Vec<f32>> = lp_hint.and_then(|h| {
        (h.len() == model.num_cols as usize).then(|| {
            h.iter()
                .map(|&v| if v.is_finite() { v as f32 } else { 0.0 })
                .collect()
        })
    });

    let raw = dispatch_backend(&model, hint_f32.as_deref(), config);

    let verify_timer = Timer::start();
    let mut verified_incumbents = 0_u32;
    let mut distinct_verified_solutions = 0_u32;
    let mut best_solution: Option<(f64, Vec<f64>)> = None;
    let mut seen_cands: Vec<(u64, &[f32], Option<f64>)> = Vec::new();
    let mut seen_orig_hashes: BTreeSet<u64> = BTreeSet::new();

    for (_tid, cand_f32) in &raw.candidates {
        let chash = hash_f32_slice(cand_f32);
        if let Some((_, _, cached_obj)) = seen_cands
            .iter()
            .find(|(h, prev, _)| *h == chash && *prev == cand_f32.as_slice())
        {
            if cached_obj.is_some() {
                verified_incumbents = verified_incumbents.saturating_add(1);
            }
            continue;
        }
        let verified = verify_candidate(orig_problem, map, reduced, cand_f32);
        seen_cands.push((
            chash,
            cand_f32.as_slice(),
            verified.as_ref().map(|(o, _)| *o),
        ));
        if let Some((orig_obj, orig_vals)) = verified {
            verified_incumbents = verified_incumbents.saturating_add(1);
            if seen_orig_hashes.insert(hash_f64_solution(&orig_vals)) {
                distinct_verified_solutions = distinct_verified_solutions.saturating_add(1);
            }
            let is_better = match best_solution {
                None => true,
                Some((best_obj, _)) => match orig_problem.obj_sense {
                    ObjSense::Minimize => orig_obj < best_obj - 1e-9,
                    ObjSense::Maximize => orig_obj > best_obj + 1e-9,
                },
            };
            if is_better {
                best_solution = Some((orig_obj, orig_vals));
            }
        }
    }
    let verify_s = verify_timer.elapsed_s();
    let total_s = total_timer.elapsed_s();

    let feasible_trajectories = raw
        .summaries
        .iter()
        .filter(|s| s.best_viol_count == 0)
        .count() as u32;
    let trajectories_run = raw.summaries.len() as u32;
    let traj_steps = f64::from(trajectories_run) * f64::from(config.steps);
    let traj_steps_per_sec = if raw.kernel_s > 1e-9 {
        traj_steps / raw.kernel_s
    } else {
        0.0
    };

    let report = GpuPrimalReport {
        adapter_name: raw.adapter_name,
        backend_used: raw.backend_used,
        trajectories_run,
        steps_per_trajectory: config.steps,
        feasible_trajectories,
        verified_incumbents,
        distinct_verified_solutions,
        best_verified_obj: best_solution.as_ref().map(|(obj, _)| *obj),
        upload_s: raw.upload_s,
        kernel_s: raw.kernel_s,
        readback_s: raw.readback_s,
        verify_s,
        total_s,
        traj_steps_per_sec,
    };

    GpuPrimalOutput {
        report,
        best_solution,
    }
}

/// Converts a reduced-space `f32` candidate to exact `f64`, unmaps it via [`PresolveMap`],
/// and validates it strictly against `orig_problem` via [`verify_original_solution`].
#[must_use]
pub fn verify_candidate(
    orig_problem: &MipProblem,
    map: &PresolveMap,
    reduced: &MipProblem,
    candidate_f32: &[f32],
) -> Option<(f64, Vec<f64>)> {
    if candidate_f32.len() != reduced.num_vars() {
        return None;
    }
    let mut reduced_f64 = Vec::with_capacity(candidate_f32.len());
    for (var, &raw) in reduced.vars.iter().zip(candidate_f32.iter()) {
        if !raw.is_finite() {
            return None;
        }
        let mut val = f64::from(raw);
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            val = val.round();
        }
        if var.lb.is_finite() && val < var.lb {
            val = var.lb;
        }
        if var.ub.is_finite() && val > var.ub {
            val = var.ub;
        }
        reduced_f64.push(val);
    }
    let orig_vals = map.unmap_solution(&reduced_f64);
    verify_original_solution(orig_problem, &orig_vals).map(|obj| (obj, orig_vals))
}

fn dispatch_backend(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
) -> RawBatchOutput {
    if config.trajectories == 0 {
        return RawBatchOutput {
            adapter_name: "None (0 trajectories)".to_string(),
            backend_used: GpuBackend::CpuReference,
            summaries: Vec::new(),
            candidates: Vec::new(),
            upload_s: 0.0,
            kernel_s: 0.0,
            readback_s: 0.0,
        };
    }

    match config.backend {
        GpuBackend::CpuReference => {
            run_cpu_reference_batch(model, lp_hint, config, "CPU Reference (single-threaded)")
        }
        GpuBackend::Auto | GpuBackend::MetalGpu => {
            #[cfg(feature = "gpu")]
            {
                if let Some(gpu_out) = metal_fj::try_run_metal_batch(model, lp_hint, config) {
                    return gpu_out;
                }
                run_cpu_reference_batch(model, lp_hint, config, "CPU Reference (no GPU adapter)")
            }
            #[cfg(not(feature = "gpu"))]
            {
                run_cpu_reference_batch(
                    model,
                    lp_hint,
                    config,
                    "CPU Reference (gpu feature disabled)",
                )
            }
        }
    }
}

pub(crate) fn select_winning_tids(summaries: &[TrajectorySummary], limit: usize) -> Vec<u32> {
    let mut ranked: Vec<&TrajectorySummary> = summaries.iter().collect();
    ranked.sort_by(|a, b| {
        a.best_viol_count
            .cmp(&b.best_viol_count)
            .then_with(|| {
                if a.best_viol_count == 0 {
                    a.best_obj.total_cmp(&b.best_obj)
                } else {
                    a.best_viol_sum.total_cmp(&b.best_viol_sum)
                }
            })
            .then_with(|| a.tid.cmp(&b.tid))
    });

    // Prioritize distinct (best_viol_count, best_obj) buckets first to maximize verified
    // trajectory diversity, then backfill remaining slots from the top ranked trajectories.
    let mut selected = Vec::with_capacity(limit.min(ranked.len()));
    let mut seen_keys: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut deferred = Vec::new();
    for s in ranked {
        let key = (s.best_viol_count, s.best_obj.to_bits());
        if seen_keys.insert(key) {
            selected.push(s.tid);
            if selected.len() >= limit {
                return selected;
            }
        } else {
            deferred.push(s.tid);
        }
    }
    for tid in deferred {
        if selected.len() >= limit {
            break;
        }
        selected.push(tid);
    }
    selected
}

fn hash_f32_slice(vals: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in vals {
        let bits = if v == 0.0 { 0_u32 } else { v.to_bits() };
        h ^= u64::from(bits);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn hash_f64_solution(vals: &[f64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in vals {
        let q = if v.abs() < 1e-9 {
            0_i64
        } else {
            (v * 1e6).round().clamp(i64::MIN as f64, i64::MAX as f64) as i64
        };
        h ^= q.cast_unsigned();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn encode_lo_bound(v: f64) -> f32 {
    if v.is_finite() {
        v.clamp(-FINITE_BOUND_CAP, FINITE_BOUND_CAP) as f32
    } else {
        NO_BOUND_LO
    }
}

#[inline]
fn encode_hi_bound(v: f64) -> f32 {
    if v.is_finite() {
        v.clamp(-FINITE_BOUND_CAP, FINITE_BOUND_CAP) as f32
    } else {
        NO_BOUND_HI
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, RowSense, Variable};

    pub(crate) fn synthetic_binary_mip() -> MipProblem {
        // Minimize sum c_j x_j subject to set-covering + knapsack constraints.
        // Optimal solution: x = [1, 0, 1, 0, 1, 0] with obj = 2 + 3 + 1 = 6.
        let costs = [2.0, 5.0, 3.0, 6.0, 1.0, 4.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(i, &c)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: c,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "cov0".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "cov1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "cov2".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(4), ColIdx(5)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "cap".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: (0..6).map(ColIdx).collect(),
                vals: vec![1.0; 6],
            },
            ConstraintRow {
                name: "eq_pair".to_string(),
                sense: RowSense::Eq,
                lhs: 2.0,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
        ];
        MipProblem::new(
            "synth_gpu_bin".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    pub(crate) fn identity_map(prob: &MipProblem) -> PresolveMap {
        PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        }
    }

    #[test]
    fn cpu_reference_finds_verified_optimal_and_rejects_corrupted_candidate() {
        let prob = synthetic_binary_mip();
        let map = identity_map(&prob);
        let lp = LpProblem::from_mip(&prob, None, None);
        let scaled = ScaledLpModel::from_lp(&lp);

        let cfg = GpuPrimalConfig {
            trajectories: 32,
            steps: 64,
            seed: 42,
            backend: GpuBackend::CpuReference,
        };
        let out = run_batched_primal_search(&prob, &prob, &map, scaled, None, cfg);
        assert_eq!(out.report.backend_used, GpuBackend::CpuReference);
        assert_eq!(out.report.trajectories_run, 32);
        assert!(out.report.feasible_trajectories > 0);
        assert!(out.report.verified_incumbents > 0);

        assert!(out.best_solution.is_some());
        if let Some((best_obj, best_vals)) = out.best_solution {
            assert!(
                (best_obj - 6.0).abs() <= 1e-6,
                "expected optimal 6.0, got {best_obj}"
            );
            assert_eq!(verify_original_solution(&prob, &best_vals), Some(best_obj));
        }

        // Corrupted candidate violating cov0 (x0 = x1 = 0) MUST be rejected by verify_candidate.
        let corrupted = vec![0.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        assert!(verify_candidate(&prob, &map, &prob, &corrupted).is_none());

        // Non-finite candidate MUST also be rejected.
        let nan_cand = vec![f32::NAN, 0.0, 1.0, 0.0, 1.0, 0.0];
        assert!(verify_candidate(&prob, &map, &prob, &nan_cand).is_none());
    }

    #[test]
    fn cpu_reference_works_after_presolve_unmapping() {
        let prob = synthetic_binary_mip();
        let pre = presolve_mip(&prob, None);
        if pre.reduced.num_vars() == 0 {
            return;
        }
        let lp = LpProblem::from_mip(&pre.reduced, None, None);
        let scaled = ScaledLpModel::from_lp(&lp);
        let cfg = GpuPrimalConfig {
            trajectories: 16,
            steps: 40,
            seed: 7,
            backend: GpuBackend::CpuReference,
        };
        let out = run_batched_primal_search(&prob, &pre.reduced, &pre.map, scaled, None, cfg);
        if let Some((obj, vals)) = out.best_solution {
            assert_eq!(verify_original_solution(&prob, &vals), Some(obj));
        }
    }

    pub(crate) fn synthetic_assignment_mip() -> MipProblem {
        // 4x4 assignment problem (equality-constrained: single-var flips are impossible!).
        // Optimal assignment: (0,0)=2 + (1,1)=1 + (2,2)=2 + (3,3)=1 = 6.
        #[rustfmt::skip]
        let cost = [
            2.0, 9.0, 8.0, 7.0,
            8.0, 1.0, 9.0, 6.0,
            7.0, 8.0, 2.0, 9.0,
            6.0, 7.0, 8.0, 1.0,
        ];
        let vars: Vec<Variable> = cost
            .iter()
            .enumerate()
            .map(|(k, &c)| Variable {
                name: format!("x_{}_{}", k / 4, k % 4),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: c,
            })
            .collect();
        let mut rows = Vec::new();
        for i in 0..4 {
            rows.push(ConstraintRow {
                name: format!("row_{i}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..4).map(|j| ColIdx((i * 4 + j) as u32)).collect(),
                vals: vec![1.0; 4],
            });
        }
        for j in 0..4 {
            rows.push(ConstraintRow {
                name: format!("col_{j}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..4).map(|i| ColIdx((i * 4 + j) as u32)).collect(),
                vals: vec![1.0; 4],
            });
        }
        MipProblem::new(
            "synth_assign4".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn stratified_portfolio_escapes_equality_local_optima_and_finds_diverse_solutions() {
        let prob = synthetic_assignment_mip();
        let map = identity_map(&prob);
        let lp = LpProblem::from_mip(&prob, None, None);
        let scaled = ScaledLpModel::from_lp(&lp);
        let cfg = GpuPrimalConfig {
            trajectories: 64,
            steps: 128,
            seed: 42,
            backend: GpuBackend::CpuReference,
        };
        let out = run_batched_primal_search(&prob, &prob, &map, scaled, None, cfg);
        assert!(out.report.feasible_trajectories > 0);
        assert!(out.report.distinct_verified_solutions >= 1);
        assert!(out.best_solution.is_some());
        if let Some((obj, vals)) = out.best_solution {
            assert_eq!(verify_original_solution(&prob, &vals), Some(obj));
            assert!(
                (obj - 6.0).abs() <= 1e-6,
                "expected optimal assignment obj 6.0, got {obj}"
            );
        }
    }

    #[test]
    fn solve_mip_enable_gpu_is_deterministic_and_paranoia_safe() {
        use crate::paranoia::DebugSolution;
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;

        let prob = synthetic_assignment_mip();
        // Optimal assignment x_{i,i} = 1 with obj = 6.0.
        let mut opt_vals = vec![0.0; 16];
        for i in 0..4 {
            opt_vals[i * 4 + i] = 1.0;
        }
        let default_cfg = SolveConfig::default();
        assert!(!default_cfg.enable_gpu);
        let base_out = solve_mip(&prob, &default_cfg);
        assert_eq!(base_out.stats.status, SolveStatus::Optimal);

        let gpu_cfg = SolveConfig {
            enable_gpu: true,
            seed: 42,
            deterministic: true,
            debug_solution: Some(DebugSolution::new(opt_vals, 1e-6)),
            ..SolveConfig::default()
        };
        let r1 = solve_mip(&prob, &gpu_cfg);
        let r2 = solve_mip(&prob, &gpu_cfg);
        assert_eq!(r1.stats.status, SolveStatus::Optimal);
        assert_eq!(r1.stats.status, r2.stats.status);
        assert_eq!(r1.stats.primal_bound, r2.stats.primal_bound);
        assert_eq!(r1.stats.dual_bound, r2.stats.dual_bound);
        assert_eq!(r1.stats.nodes, r2.stats.nodes);
        assert!(r1.solution.is_some());
        if let Some(sol) = r1.solution {
            assert!((sol.obj_value - 6.0).abs() <= 1e-6);
            assert_eq!(
                verify_original_solution(&prob, &sol.values),
                Some(sol.obj_value)
            );
        }
    }
}
