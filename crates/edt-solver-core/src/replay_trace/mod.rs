//! Opt-in, versioned, byte-bounded counterfactual replay trace emitted by `edt-solver-core`.

mod codec;

pub(crate) use codec::disabled_component_names;
pub use codec::{estimate_record_bytes, fingerprint_lp, fingerprint_mip};

use crate::lp::{LpProblem, LpStatus};
use crate::problem::MipProblem;
use serde::{Deserialize, Serialize};

pub const REPLAY_TRACE_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_REPLAY_TRACE_MAX_BYTES: usize = 16 * 1024 * 1024;
pub(super) const SUMMARY_RESERVE_BYTES: usize = 320;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayTraceConfig {
    pub max_bytes: usize,
}

impl Default for ReplayTraceConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_REPLAY_TRACE_MAX_BYTES,
        }
    }
}

/// Lossless JSON encoding for binary64 bounds including `±inf`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundVal(pub f64);

impl Serialize for BoundVal {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else if self.0.is_sign_positive() {
            serializer.serialize_str("+inf")
        } else if self.0.is_sign_negative() {
            serializer.serialize_str("-inf")
        } else {
            serializer.serialize_str("nan")
        }
    }
}

impl<'de> Deserialize<'de> for BoundVal {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoundVisitor;
        impl serde::de::Visitor<'_> for BoundVisitor {
            type Value = BoundVal;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a finite f64 or \"+inf\" / \"-inf\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(BoundVal(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(BoundVal(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(BoundVal(v as f64))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "+inf" | "inf" | "Infinity" => Ok(BoundVal(f64::INFINITY)),
                    "-inf" | "-Infinity" => Ok(BoundVal(f64::NEG_INFINITY)),
                    _ => Err(E::custom(format!("invalid bound value: {v}"))),
                }
            }
        }
        deserializer.deserialize_any(BoundVisitor)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CutScope {
    Global,
    LocalOnly,
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpochReason {
    InitialTree,
    SearchRestart,
    ModelChanged,
    CutEpoch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayLpStatus {
    Optimal,
    Infeasible,
    DualCutoff,
    Unbounded,
    IterationLimit,
    TimeLimit,
    NumericalError,
}

impl From<LpStatus> for ReplayLpStatus {
    fn from(status: LpStatus) -> Self {
        match status {
            LpStatus::Optimal => Self::Optimal,
            LpStatus::Infeasible => Self::Infeasible,
            LpStatus::DualCutoff => Self::DualCutoff,
            LpStatus::Unbounded => Self::Unbounded,
            LpStatus::IterationLimit => Self::IterationLimit,
            LpStatus::TimeLimit => Self::TimeLimit,
            LpStatus::NumericalError => Self::NumericalError,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayHeader {
    pub schema_version: u32,
    pub instance: String,
    pub model_fingerprint: String,
    pub seed: u64,
    pub threads: usize,
    pub deterministic: bool,
    pub node_limit: Option<u64>,
    pub lp_iter_limit: Option<u64>,
    pub work_limit: Option<u64>,
    pub max_bytes: usize,
    pub lp_method: String,
    pub disabled_components: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayEpoch {
    pub seq: u64,
    pub epoch: u32,
    pub reason: EpochReason,
    pub matrix_fingerprint: String,
    pub num_cols: usize,
    pub num_rows: usize,
    pub num_base_rows: usize,
    pub num_cut_rows: usize,
    pub cut_scope: CutScope,
    pub incumbent_min_obj: Option<f64>,
    pub incumbent_dependent_bounds: bool,
    pub base_lb: Vec<BoundVal>,
    pub base_ub: Vec<BoundVal>,
    pub int_vars: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedCertRow {
    pub row_idx: usize,
    pub multiplier: f64,
    pub side: f64,
    pub is_upper_side: bool,
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedCertificate {
    pub cut_scope: CutScope,
    pub incumbent_dependent: bool,
    pub rows: Vec<SignedCertRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayNodeLp {
    pub seq: u64,
    pub epoch: u32,
    pub worker: u32,
    pub node_id: u64,
    pub parent_id: Option<u64>,
    pub depth: u32,
    pub matrix_fingerprint: String,
    pub cut_scope: CutScope,
    pub incumbent_min_obj: Option<f64>,
    pub dual_cutoff_active: bool,
    pub has_rc_fix_delta: bool,
    pub bound_deltas: Vec<(usize, BoundVal, BoundVal)>,
    pub lp_status: ReplayLpStatus,
    pub lp_iters: u64,
    pub lp_obj: Option<f64>,
    pub work_units: u64,
    pub node_work: u64,
    pub certificate: Option<SignedCertificate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplaySummary {
    pub seq: u64,
    pub schema_version: u32,
    pub max_bytes: usize,
    pub bytes_used: usize,
    pub emitted_events: u64,
    pub dropped_events: u64,
    pub dropped_bytes: u64,
    pub truncated: bool,
    pub first_dropped_seq: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplayRecord {
    Header(ReplayHeader),
    Epoch(Box<ReplayEpoch>),
    NodeLp(Box<ReplayNodeLp>),
    Summary(ReplaySummary),
}

/// Completed opt-in counterfactual replay trace returned to the caller/CLI for serialization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayTrace {
    pub records: Vec<ReplayRecord>,
    pub summary: ReplaySummary,
}

#[derive(Debug, Clone)]
pub(crate) struct ReplayRecorder {
    max_bytes: usize,
    bytes_used: usize,
    next_seq: u64,
    emitted_events: u64,
    dropped_events: u64,
    dropped_bytes: u64,
    first_dropped_seq: Option<u64>,
    epoch: u32,
    next_virtual_node_id: u64,
    current_matrix_fp: String,
    current_cut_scope: CutScope,
    epoch_incumbent_dependent: bool,
    records: Vec<ReplayRecord>,
}

pub(crate) struct NodeLpRecordInput<'a> {
    pub worker: u32,
    pub node_id: u64,
    pub parent_id: Option<u64>,
    pub depth: u32,
    pub incumbent_min_obj: Option<f64>,
    pub dual_cutoff_active: bool,
    pub has_rc_fix_delta: bool,
    pub lp: &'a LpProblem,
    pub base_lb: &'a [f64],
    pub base_ub: &'a [f64],
    pub node_lb: &'a [f64],
    pub node_ub: &'a [f64],
    pub lp_status: LpStatus,
    pub lp_iters: u64,
    pub lp_obj: f64,
    pub work_units: u64,
    pub node_work: u64,
    pub farkas_ray: Option<&'a [(usize, f64)]>,
}

pub(crate) struct EpochStartInput<'a> {
    pub reason: EpochReason,
    pub reduced: &'a MipProblem,
    pub lp: &'a LpProblem,
    pub base_lb: &'a [f64],
    pub base_ub: &'a [f64],
    pub int_vars: &'a [usize],
    pub incumbent_min_obj: Option<f64>,
    pub incumbent_dependent_bounds: bool,
}

impl ReplayRecorder {
    #[must_use]
    pub(crate) fn new(header: ReplayHeader) -> Self {
        let max_bytes = header.max_bytes;
        let rec = ReplayRecord::Header(header);
        let rec_bytes = estimate_record_bytes(&rec);
        let mut recorder = Self {
            max_bytes,
            bytes_used: 0,
            next_seq: 1,
            emitted_events: 0,
            dropped_events: 0,
            dropped_bytes: 0,
            first_dropped_seq: None,
            epoch: 0,
            next_virtual_node_id: 1u64 << 48,
            current_matrix_fp: String::new(),
            current_cut_scope: CutScope::Global,
            epoch_incumbent_dependent: false,
            records: Vec::new(),
        };
        if rec_bytes <= max_bytes {
            recorder.bytes_used = rec_bytes;
            recorder.emitted_events = 1;
            recorder.records.push(rec);
        } else {
            recorder.dropped_events = 1;
            recorder.dropped_bytes = rec_bytes as u64;
            recorder.first_dropped_seq = Some(0);
        }
        recorder
    }

    fn try_push(&mut self, seq: u64, rec: ReplayRecord) -> bool {
        let rec_bytes = estimate_record_bytes(&rec);
        let reserve = SUMMARY_RESERVE_BYTES.min(self.max_bytes);
        let limit = self.max_bytes.saturating_sub(reserve);
        if self.bytes_used.saturating_add(rec_bytes) <= limit {
            self.bytes_used = self.bytes_used.saturating_add(rec_bytes);
            self.emitted_events += 1;
            self.records.push(rec);
            true
        } else {
            self.dropped_events += 1;
            self.dropped_bytes = self.dropped_bytes.saturating_add(rec_bytes as u64);
            if self.first_dropped_seq.is_none() {
                self.first_dropped_seq = Some(seq);
            }
            false
        }
    }

    pub(crate) fn start_epoch(&mut self, input: &EpochStartInput<'_>) {
        if input.reason != EpochReason::InitialTree {
            self.epoch = self.epoch.saturating_add(1);
        }
        let matrix_fp = fingerprint_lp(input.lp, input.reduced);
        let num_base_rows = input.reduced.num_rows().min(input.lp.num_rows);
        let num_cut_rows = input.lp.num_rows.saturating_sub(num_base_rows);
        let cut_scope = CutScope::Global;

        self.current_matrix_fp.clone_from(&matrix_fp);
        self.current_cut_scope = cut_scope;
        self.epoch_incumbent_dependent = input.incumbent_dependent_bounds;

        let seq = self.next_seq;
        self.next_seq += 1;
        let event = ReplayEpoch {
            seq,
            epoch: self.epoch,
            reason: input.reason,
            matrix_fingerprint: matrix_fp,
            num_cols: input.lp.num_cols,
            num_rows: input.lp.num_rows,
            num_base_rows,
            num_cut_rows,
            cut_scope,
            incumbent_min_obj: input.incumbent_min_obj,
            incumbent_dependent_bounds: input.incumbent_dependent_bounds,
            base_lb: input.base_lb.iter().map(|&v| BoundVal(v)).collect(),
            base_ub: input.base_ub.iter().map(|&v| BoundVal(v)).collect(),
            int_vars: input.int_vars.to_vec(),
        };
        let _ = self.try_push(seq, ReplayRecord::Epoch(Box::new(event)));
    }

    pub(crate) fn alloc_virtual_node_id(&mut self) -> u64 {
        let id = self.next_virtual_node_id;
        self.next_virtual_node_id = self.next_virtual_node_id.saturating_add(1);
        id
    }

    pub(crate) fn epoch_incumbent_dependent(&self) -> bool {
        self.epoch_incumbent_dependent
    }

    pub(crate) fn record_node_lp(&mut self, input: &NodeLpRecordInput<'_>) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let mut bound_deltas = Vec::new();
        for j in 0..input.lp.num_cols {
            if input.node_lb[j].to_bits() != input.base_lb[j].to_bits()
                || input.node_ub[j].to_bits() != input.base_ub[j].to_bits()
            {
                bound_deltas.push((j, BoundVal(input.node_lb[j]), BoundVal(input.node_ub[j])));
            }
        }
        let certificate = input
            .farkas_ray
            .and_then(|ray| self.build_certificate(input.lp, ray));
        let lp_obj = input.lp_obj.is_finite().then_some(input.lp_obj);
        let event = ReplayNodeLp {
            seq,
            epoch: self.epoch,
            worker: input.worker,
            node_id: input.node_id,
            parent_id: input.parent_id,
            depth: input.depth,
            matrix_fingerprint: self.current_matrix_fp.clone(),
            cut_scope: self.current_cut_scope,
            incumbent_min_obj: input.incumbent_min_obj,
            dual_cutoff_active: input.dual_cutoff_active,
            has_rc_fix_delta: input.has_rc_fix_delta,
            bound_deltas,
            lp_status: input.lp_status.into(),
            lp_iters: input.lp_iters,
            lp_obj,
            work_units: input.work_units,
            node_work: input.node_work,
            certificate,
        };
        let _ = self.try_push(seq, ReplayRecord::NodeLp(Box::new(event)));
    }

    fn build_certificate(&self, lp: &LpProblem, ray: &[(usize, f64)]) -> Option<SignedCertificate> {
        let mut rows = Vec::new();
        for &(r, y) in ray {
            if y == 0.0 {
                continue;
            }
            if !y.is_finite() || r >= lp.num_rows {
                return None;
            }
            let is_upper_side = y > 0.0;
            let side = if is_upper_side {
                lp.row_rhs[r]
            } else {
                lp.row_lhs[r]
            };
            if !side.is_finite() {
                return None;
            }
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            rows.push(SignedCertRow {
                row_idx: r,
                multiplier: y,
                side,
                is_upper_side,
                cols: lp.row_cols[start..end].to_vec(),
                vals: lp.row_vals[start..end].to_vec(),
            });
        }
        (!rows.is_empty()).then_some(SignedCertificate {
            cut_scope: self.current_cut_scope,
            incumbent_dependent: self.epoch_incumbent_dependent,
            rows,
        })
    }

    #[must_use]
    pub(crate) fn finish(mut self) -> ReplayTrace {
        let seq = self.next_seq;
        let summary_base = ReplaySummary {
            seq,
            schema_version: REPLAY_TRACE_SCHEMA_VERSION,
            max_bytes: self.max_bytes,
            bytes_used: self.bytes_used,
            emitted_events: self.emitted_events,
            dropped_events: self.dropped_events,
            dropped_bytes: self.dropped_bytes,
            truncated: self.dropped_events > 0,
            first_dropped_seq: self.first_dropped_seq,
        };
        let sum_rec = ReplayRecord::Summary(summary_base.clone());
        let sum_bytes = estimate_record_bytes(&sum_rec);
        let mut final_summary = summary_base;
        if self.bytes_used.saturating_add(sum_bytes) <= self.max_bytes {
            final_summary.bytes_used = self.bytes_used.saturating_add(sum_bytes);
            final_summary.emitted_events = self.emitted_events + 1;
            self.records
                .push(ReplayRecord::Summary(final_summary.clone()));
        } else {
            final_summary.dropped_events += 1;
            final_summary.dropped_bytes =
                final_summary.dropped_bytes.saturating_add(sum_bytes as u64);
            final_summary.truncated = true;
            if final_summary.first_dropped_seq.is_none() {
                final_summary.first_dropped_seq = Some(seq);
            }
        }
        ReplayTrace {
            records: self.records,
            summary: final_summary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    fn tiny_mip() -> MipProblem {
        MipProblem::new(
            "tiny".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: f64::NEG_INFINITY,
                    ub: f64::INFINITY,
                    obj: 2.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, -1.0],
            }],
        )
    }

    #[test]
    fn bound_val_preserves_finite_and_infinite_values() {
        let vals = [
            BoundVal(f64::NEG_INFINITY),
            BoundVal(-3.5),
            BoundVal(0.0),
            BoundVal(f64::INFINITY),
        ];
        assert!(vals[0].0.is_infinite() && vals[0].0.is_sign_negative());
        assert_eq!(vals[1].0, -3.5);
        assert_eq!(vals[2].0, 0.0);
        assert!(vals[3].0.is_infinite() && vals[3].0.is_sign_positive());
    }

    #[test]
    fn recorder_enforces_byte_cap_and_reports_drops() {
        let mip = tiny_mip();
        let lp = LpProblem::from_mip(&mip, None, None);
        let header = ReplayHeader {
            schema_version: REPLAY_TRACE_SCHEMA_VERSION,
            instance: "tiny".to_string(),
            model_fingerprint: fingerprint_mip(&mip),
            seed: 42,
            threads: 1,
            deterministic: true,
            node_limit: Some(10),
            lp_iter_limit: None,
            work_limit: None,
            max_bytes: 2_000,
            lp_method: "auto".to_string(),
            disabled_components: Vec::new(),
        };
        let mut rec = ReplayRecorder::new(header);
        rec.start_epoch(&EpochStartInput {
            reason: EpochReason::InitialTree,
            reduced: &mip,
            lp: &lp,
            base_lb: &lp.col_lb,
            base_ub: &lp.col_ub,
            int_vars: &[0],
            incumbent_min_obj: None,
            incumbent_dependent_bounds: false,
        });
        for k in 1..=20u64 {
            rec.record_node_lp(&NodeLpRecordInput {
                worker: 0,
                node_id: k,
                parent_id: Some(k - 1),
                depth: k as u32,
                incumbent_min_obj: None,
                dual_cutoff_active: false,
                has_rc_fix_delta: false,
                lp: &lp,
                base_lb: &lp.col_lb,
                base_ub: &lp.col_ub,
                node_lb: &[1.0, f64::NEG_INFINITY],
                node_ub: &[1.0, f64::INFINITY],
                lp_status: LpStatus::Optimal,
                lp_iters: 3,
                lp_obj: -1.0,
                work_units: k * 10,
                node_work: 10,
                farkas_ray: None,
            });
        }
        let trace = rec.finish();
        assert!(trace.summary.truncated);
        assert!(trace.summary.dropped_events > 0);
        assert!(trace.summary.first_dropped_seq.is_some());
        let actual_bytes: usize = trace.records.iter().map(estimate_record_bytes).sum();
        assert!(actual_bytes <= 2_000);
        assert_eq!(actual_bytes, trace.summary.bytes_used);
    }

    #[test]
    fn fingerprints_are_deterministic_and_sensitive_to_matrix_changes() {
        let mip1 = tiny_mip();
        let mut mip2 = tiny_mip();
        mip2.rows[0].rhs = 2.0;
        assert_eq!(fingerprint_mip(&mip1), fingerprint_mip(&tiny_mip()));
        assert_ne!(fingerprint_mip(&mip1), fingerprint_mip(&mip2));
        let lp1 = LpProblem::from_mip(&mip1, None, None);
        let lp2 = LpProblem::from_mip(&mip2, None, None);
        assert_eq!(fingerprint_lp(&lp1, &mip1), fingerprint_lp(&lp1, &mip1));
        assert_ne!(fingerprint_lp(&lp1, &mip1), fingerprint_lp(&lp2, &mip2));
    }
}
