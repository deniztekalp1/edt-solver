//! Lightweight JSON counterfactual state snapshots for in-tree LNS and numerical LP failures.

use crate::index::ColIdx;
use crate::lp::{Basis, LpProblem, VarStatus, VarStatusKind, csr_to_csc};
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// Current schema version written into counterfactual replay snapshot files.
pub const REPLAY_SCHEMA_VERSION: u32 = 1;

/// Optional output paths for one-shot counterfactual state snapshot capture.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotCaptureConfig {
    pub lns_snapshot: Option<PathBuf>,
    pub num_fail_snapshot: Option<PathBuf>,
}

impl SnapshotCaptureConfig {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lns_snapshot.is_none() && self.num_fail_snapshot.is_none()
    }
}

mod bound_f64 {
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::borrow::Borrow;
    use std::fmt;

    pub fn serialize<T: Borrow<f64>, S: Serializer>(val: &T, ser: S) -> Result<S::Ok, S::Error> {
        let v = *val.borrow();
        if v.is_finite() {
            ser.serialize_f64(v)
        } else if v.is_nan() {
            ser.serialize_str("nan")
        } else if v.is_sign_positive() {
            ser.serialize_str("+inf")
        } else {
            ser.serialize_str("-inf")
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<f64, D::Error> {
        struct BoundVisitor;

        impl Visitor<'_> for BoundVisitor {
            type Value = f64;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a finite f64 or one of \"+inf\", \"-inf\", \"nan\"")
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
                Ok(v)
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
                Ok(v as f64)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
                Ok(v as f64)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
                match v {
                    "+inf" | "inf" | "Infinity" => Ok(f64::INFINITY),
                    "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
                    "nan" | "NaN" => Ok(f64::NAN),
                    other => Err(E::custom(format!("invalid bound float '{other}'"))),
                }
            }
        }

        de.deserialize_any(BoundVisitor)
    }
}

mod bound_f64_vec {
    use super::bound_f64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(transparent)]
    struct BoundItem(#[serde(with = "bound_f64")] f64);

    pub fn serialize<S: Serializer>(vals: &[f64], ser: S) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<BoundItem> = vals.iter().copied().map(BoundItem).collect();
        wrapped.serialize(ser)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<f64>, D::Error> {
        let wrapped = Vec::<BoundItem>::deserialize(de)?;
        Ok(wrapped.into_iter().map(|b| b.0).collect())
    }
}

/// Serializable variable entry inside an [`LnsProblemSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LnsVarSnapshot {
    pub name: String,
    pub var_type: VarType,
    #[serde(with = "bound_f64")]
    pub lb: f64,
    #[serde(with = "bound_f64")]
    pub ub: f64,
    pub obj: f64,
}

/// Serializable constraint row inside an [`LnsProblemSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LnsRowSnapshot {
    pub name: String,
    pub sense: RowSense,
    #[serde(with = "bound_f64")]
    pub lhs: f64,
    #[serde(with = "bound_f64")]
    pub rhs: f64,
    pub cols: Vec<u32>,
    pub vals: Vec<f64>,
}

/// Presolved [`MipProblem`] snapshot supporting infinite bounds cleanly in JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LnsProblemSnapshot {
    pub name: String,
    pub obj_name: String,
    pub sense: ObjSense,
    pub obj_offset: f64,
    pub vars: Vec<LnsVarSnapshot>,
    pub rows: Vec<LnsRowSnapshot>,
}

impl LnsProblemSnapshot {
    /// Captures a presolved [`MipProblem`], optionally applying tightened variable bounds.
    #[must_use]
    pub fn from_mip(
        prob: &MipProblem,
        lb_override: Option<&[f64]>,
        ub_override: Option<&[f64]>,
    ) -> Self {
        let vars = prob
            .vars
            .iter()
            .enumerate()
            .map(|(j, v)| LnsVarSnapshot {
                name: v.name.clone(),
                var_type: v.var_type,
                lb: lb_override.and_then(|s| s.get(j).copied()).unwrap_or(v.lb),
                ub: ub_override.and_then(|s| s.get(j).copied()).unwrap_or(v.ub),
                obj: v.obj,
            })
            .collect();
        let rows = prob
            .rows
            .iter()
            .map(|r| LnsRowSnapshot {
                name: r.name.clone(),
                sense: r.sense,
                lhs: r.lhs,
                rhs: r.rhs,
                cols: r.cols.iter().map(|c| c.0).collect(),
                vals: r.vals.clone(),
            })
            .collect();
        Self {
            name: prob.name.clone(),
            obj_name: prob.obj_name.clone(),
            sense: prob.obj_sense,
            obj_offset: prob.obj_offset,
            vars,
            rows,
        }
    }

    /// Reconstructs an exact [`MipProblem`] with its variable name index populated.
    #[must_use]
    pub fn to_mip(&self) -> MipProblem {
        let vars = self
            .vars
            .iter()
            .map(|v| Variable {
                name: v.name.clone(),
                var_type: v.var_type,
                lb: v.lb,
                ub: v.ub,
                obj: v.obj,
            })
            .collect();
        let rows = self
            .rows
            .iter()
            .map(|r| ConstraintRow {
                name: r.name.clone(),
                sense: r.sense,
                lhs: r.lhs,
                rhs: r.rhs,
                cols: r.cols.iter().copied().map(ColIdx).collect(),
                vals: r.vals.clone(),
            })
            .collect();
        MipProblem::new(
            self.name.clone(),
            self.obj_name.clone(),
            self.sense,
            self.obj_offset,
            vars,
            rows,
        )
    }
}

/// Counterfactual snapshot captured at the first qualifying in-tree LNS opportunity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LnsStateSnapshot {
    pub schema_version: u32,
    pub problem: LnsProblemSnapshot,
    pub incumbent_primal: Vec<f64>,
    pub incumbent_obj: f64,
    pub lp_primal: Vec<f64>,
    #[serde(with = "bound_f64")]
    pub dual_bound: f64,
    pub cutoff: Option<f64>,
    pub node_id: u64,
    pub depth: u32,
    pub seed: u64,
}

impl LnsStateSnapshot {
    /// Reconstructs the presolved [`MipProblem`] stored in this snapshot.
    #[must_use]
    pub fn to_mip_problem(&self) -> MipProblem {
        self.problem.to_mip()
    }

    /// Writes this snapshot atomically as JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating, serializing, or finalizing `path` fails.
    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        write_json_atomic(path, self)
    }

    /// Reads and deserializes an [`LnsStateSnapshot`] from JSON at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or parsing `path` fails.
    pub fn load_json(path: &Path) -> Result<Self, String> {
        read_json(path)
    }
}

/// Serializable CSR representation of a presolved [`LpProblem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LpMatrixSnapshot {
    pub orig_sense: ObjSense,
    pub min_obj_offset: f64,
    pub num_cols: usize,
    pub num_rows: usize,
    pub obj: Vec<f64>,
    #[serde(with = "bound_f64_vec")]
    pub col_lb: Vec<f64>,
    #[serde(with = "bound_f64_vec")]
    pub col_ub: Vec<f64>,
    #[serde(with = "bound_f64_vec")]
    pub row_lhs: Vec<f64>,
    #[serde(with = "bound_f64_vec")]
    pub row_rhs: Vec<f64>,
    pub row_starts: Vec<usize>,
    pub row_cols: Vec<usize>,
    pub row_vals: Vec<f64>,
}

impl LpMatrixSnapshot {
    /// Captures the CSR matrix, bounds, and objective of `lp`.
    #[must_use]
    pub fn from_lp(lp: &LpProblem) -> Self {
        Self {
            orig_sense: lp.orig_sense,
            min_obj_offset: lp.min_obj_offset,
            num_cols: lp.num_cols,
            num_rows: lp.num_rows,
            obj: lp.obj.clone(),
            col_lb: lp.col_lb.clone(),
            col_ub: lp.col_ub.clone(),
            row_lhs: lp.row_lhs.clone(),
            row_rhs: lp.row_rhs.clone(),
            row_starts: lp.row_starts.clone(),
            row_cols: lp.row_cols.clone(),
            row_vals: lp.row_vals.clone(),
        }
    }

    /// Reconstructs an [`LpProblem`] with matching CSC and CSR representations.
    #[must_use]
    pub fn to_lp(&self) -> LpProblem {
        let (col_starts, col_rows, col_vals) = csr_to_csc(
            self.num_rows,
            self.num_cols,
            &self.row_starts,
            &self.row_cols,
            &self.row_vals,
        );
        LpProblem {
            orig_sense: self.orig_sense,
            min_obj_offset: self.min_obj_offset,
            num_cols: self.num_cols,
            num_rows: self.num_rows,
            obj: self.obj.clone(),
            col_lb: self.col_lb.clone(),
            col_ub: self.col_ub.clone(),
            row_lhs: self.row_lhs.clone(),
            row_rhs: self.row_rhs.clone(),
            orig_row_map: vec![None; self.num_rows],
            col_starts,
            col_rows,
            col_vals,
            row_starts: self.row_starts.clone(),
            row_cols: self.row_cols.clone(),
            row_vals: self.row_vals.clone(),
            trivially_infeasible: false,
        }
    }
}

const BASIS_CODE_BASIC: u8 = 0;
const BASIS_CODE_AT_LOWER: u8 = 1;
const BASIS_CODE_AT_UPPER: u8 = 2;
const BASIS_CODE_FIXED: u8 = 3;
const BASIS_CODE_ZERO: u8 = 4;

fn encode_var_status(st: VarStatus) -> u8 {
    match st.kind() {
        VarStatusKind::Basic(_) => BASIS_CODE_BASIC,
        VarStatusKind::AtLower => BASIS_CODE_AT_LOWER,
        VarStatusKind::AtUpper => BASIS_CODE_AT_UPPER,
        VarStatusKind::Fixed => BASIS_CODE_FIXED,
        VarStatusKind::Zero => BASIS_CODE_ZERO,
    }
}

/// Compact `u8`-coded simplex basis status snapshot for columns and rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasisStatusSnapshot {
    pub col_status: Vec<u8>,
    pub row_status: Vec<u8>,
}

impl BasisStatusSnapshot {
    /// Encodes a simplex [`Basis`] into structural (`col_status`) and logical (`row_status`) codes.
    #[must_use]
    pub fn from_basis(basis: &Basis, num_cols: usize, num_rows: usize) -> Self {
        let col_status = (0..num_cols)
            .map(|j| {
                basis
                    .var_status
                    .get(j)
                    .copied()
                    .map_or(BASIS_CODE_ZERO, encode_var_status)
            })
            .collect();
        let row_status = (0..num_rows)
            .map(|r| {
                basis
                    .var_status
                    .get(num_cols + r)
                    .copied()
                    .map_or(BASIS_CODE_BASIC, encode_var_status)
            })
            .collect();
        Self {
            col_status,
            row_status,
        }
    }

    /// Reconstructs a validated [`Basis`] from the encoded status vectors.
    ///
    /// # Errors
    ///
    /// Returns an error if any status code is unknown or the number of basic variables
    /// does not equal `self.row_status.len()`.
    pub fn to_basis(&self) -> Result<Basis, String> {
        let num_cols = self.col_status.len();
        let num_rows = self.row_status.len();
        let mut basic_vars = Vec::with_capacity(num_rows);
        let mut var_status = Vec::with_capacity(num_cols + num_rows);
        let all_codes = self
            .col_status
            .iter()
            .chain(self.row_status.iter())
            .copied();
        for (v_idx, code) in all_codes.enumerate() {
            let st = match code {
                BASIS_CODE_BASIC => {
                    let pos = basic_vars.len();
                    let Some(bst) = VarStatus::try_basic(pos) else {
                        return Err(format!("basis position {pos} exceeds VarStatus limit"));
                    };
                    basic_vars.push(v_idx);
                    bst
                }
                BASIS_CODE_AT_LOWER => VarStatus::AT_LOWER,
                BASIS_CODE_AT_UPPER => VarStatus::AT_UPPER,
                BASIS_CODE_FIXED => VarStatus::FIXED,
                BASIS_CODE_ZERO => VarStatus::ZERO,
                other => return Err(format!("unknown basis status code {other} at var {v_idx}")),
            };
            var_status.push(st);
        }
        if basic_vars.len() != num_rows {
            return Err(format!(
                "basis basic count {} does not match row count {}",
                basic_vars.len(),
                num_rows
            ));
        }
        Ok(Basis {
            basic_vars,
            var_status,
            dse_weights: None,
        })
    }
}

/// Counterfactual snapshot captured at the first node LP numerical failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericalNodeSnapshot {
    pub schema_version: u32,
    pub lp: LpMatrixSnapshot,
    #[serde(with = "bound_f64_vec")]
    pub node_col_lb: Vec<f64>,
    #[serde(with = "bound_f64_vec")]
    pub node_col_ub: Vec<f64>,
    pub warm_basis: Option<BasisStatusSnapshot>,
    pub node_id: u64,
    pub depth: u32,
    #[serde(with = "bound_f64")]
    pub parent_dual_bound: f64,
    pub failure_status: String,
}

impl NumericalNodeSnapshot {
    /// Reconstructs the presolved [`LpProblem`] stored in this snapshot.
    #[must_use]
    pub fn to_lp_problem(&self) -> LpProblem {
        self.lp.to_lp()
    }

    /// Reconstructs the optional warm-start [`Basis`] stored in this snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error if the stored basis encoding is invalid.
    pub fn to_warm_basis(&self) -> Result<Option<Basis>, String> {
        self.warm_basis
            .as_ref()
            .map(BasisStatusSnapshot::to_basis)
            .transpose()
    }

    /// Writes this snapshot atomically as JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating, serializing, or finalizing `path` fails.
    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        write_json_atomic(path, self)
    }

    /// Reads and deserializes a [`NumericalNodeSnapshot`] from JSON at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or parsing `path` fails.
    pub fn load_json(path: &Path) -> Result<Self, String> {
        read_json(path)
    }
}

fn atomic_temp_path(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snapshot.json");
    let tmp_name = format!(".{file_name}.{pid}.tmp");
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

fn write_json_atomic<T: Serialize>(target: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create snapshot dir {}: {e}", parent.display()))?;
    }
    let tmp_path = atomic_temp_path(target);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("failed to create temp snapshot {}: {e}", tmp_path.display()))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, value)
            .map_err(|e| format!("failed to serialize snapshot JSON: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("failed to flush snapshot {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to finalize snapshot {}: {err}",
            target.display()
        ));
    }
    Ok(())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let file =
        File::open(path).map_err(|e| format!("failed to open snapshot {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    serde_json::from_reader(reader)
        .map_err(|e| format!("failed to parse snapshot {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{LpConfig, LpStatus, solve_lp, solve_lp_with_basis};

    fn sample_mip_with_inf_bounds() -> MipProblem {
        MipProblem::new(
            "replay_unit".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            2.5,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: -3.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Continuous,
                    lb: f64::NEG_INFINITY,
                    ub: 10.0,
                    obj: 1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r_le".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 7.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![3.0, 2.0],
                },
                ConstraintRow {
                    name: "r_ge".to_string(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        )
    }

    fn temp_snapshot_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "edt_solver_replay_{tag}_{}.json",
            std::process::id()
        ))
    }

    #[test]
    fn lns_snapshot_roundtrips_json_and_reconstructs_exact_mip() {
        let mip = sample_mip_with_inf_bounds();
        let snap = LnsStateSnapshot {
            schema_version: REPLAY_SCHEMA_VERSION,
            problem: LnsProblemSnapshot::from_mip(&mip, None, None),
            incumbent_primal: vec![1.0, 2.0, 0.0],
            incumbent_obj: -8.5,
            lp_primal: vec![1.0, 2.0, -1.0],
            dual_bound: -9.5,
            cutoff: Some(-8.5),
            node_id: 7,
            depth: 3,
            seed: 42,
        };
        let path = temp_snapshot_path("lns_rt");
        assert!(snap.save_json(&path).is_ok());
        let loaded = LnsStateSnapshot::load_json(&path);
        let _ = fs::remove_file(&path);
        assert!(loaded.is_ok(), "load_json failed: {loaded:?}");
        if let Ok(rt) = loaded {
            assert_eq!(rt, snap);
            let rebuilt = rt.to_mip_problem();
            assert_eq!(rebuilt.name, mip.name);
            assert_eq!(rebuilt.obj_sense, mip.obj_sense);
            assert_eq!(rebuilt.obj_offset.to_bits(), mip.obj_offset.to_bits());
            assert_eq!(rebuilt.num_vars(), mip.num_vars());
            assert_eq!(rebuilt.num_rows(), mip.num_rows());
            assert_eq!(rebuilt.col_by_name("x1"), Some(ColIdx(1)));
            assert!(rebuilt.vars[1].ub.is_infinite() && rebuilt.vars[1].ub.is_sign_positive());
            assert!(rebuilt.vars[2].lb.is_infinite() && rebuilt.vars[2].lb.is_sign_negative());
            assert!(rebuilt.rows[0].lhs.is_infinite() && rebuilt.rows[0].lhs.is_sign_negative());
            assert!(rebuilt.rows[1].rhs.is_infinite() && rebuilt.rows[1].rhs.is_sign_positive());
        }
    }

    #[test]
    fn numerical_node_snapshot_roundtrips_json_and_reconstructs_lp_and_basis() {
        let mip = sample_mip_with_inf_bounds();
        let lp = LpProblem::from_mip(&mip, None, None);
        let lp_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(lp_sol.status, LpStatus::Optimal);

        let mut node_lb = lp.col_lb.clone();
        let mut node_ub = lp.col_ub.clone();
        node_lb[0] = 1.0;
        node_ub[1] = 2.0;

        let snap = NumericalNodeSnapshot {
            schema_version: REPLAY_SCHEMA_VERSION,
            lp: LpMatrixSnapshot::from_lp(&lp),
            node_col_lb: node_lb.clone(),
            node_col_ub: node_ub.clone(),
            warm_basis: Some(BasisStatusSnapshot::from_basis(
                &lp_sol.basis,
                lp.num_cols,
                lp.num_rows,
            )),
            node_id: 11,
            depth: 4,
            parent_dual_bound: -9.5,
            failure_status: "NumericalError".to_string(),
        };
        let path = temp_snapshot_path("num_rt");
        assert!(snap.save_json(&path).is_ok());
        let loaded = NumericalNodeSnapshot::load_json(&path);
        let _ = fs::remove_file(&path);
        assert!(loaded.is_ok(), "load_json failed: {loaded:?}");
        if let Ok(rt) = loaded {
            assert_eq!(rt, snap);
            let rebuilt_lp = rt.to_lp_problem();
            assert_eq!(rebuilt_lp.num_cols, lp.num_cols);
            assert_eq!(rebuilt_lp.num_rows, lp.num_rows);
            assert_eq!(rebuilt_lp.col_starts, lp.col_starts);
            assert_eq!(rebuilt_lp.col_rows, lp.col_rows);
            assert_eq!(rebuilt_lp.col_vals, lp.col_vals);
            assert_eq!(rebuilt_lp.row_starts, lp.row_starts);
            assert_eq!(rebuilt_lp.row_cols, lp.row_cols);
            assert_eq!(rebuilt_lp.row_vals, lp.row_vals);
            let basis_res = rt.to_warm_basis();
            assert!(basis_res.is_ok(), "basis decode failed: {basis_res:?}");
            if let Ok(Some(rebuilt_basis)) = basis_res {
                assert_eq!(rebuilt_basis.basic_vars.len(), lp.num_rows);
                assert_eq!(rebuilt_basis.var_status.len(), lp.num_cols + lp.num_rows);
                let warm_sol =
                    solve_lp_with_basis(&rebuilt_lp, &rebuilt_basis, &LpConfig::default());
                assert_eq!(warm_sol.status, LpStatus::Optimal);
                assert!((warm_sol.obj_value - lp_sol.obj_value).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn solve_mip_captures_lns_snapshot_once_when_configured() {
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;
        use crate::toggles::SolverToggles;

        let profits = [
            -13.0, -11.0, -9.0, -8.0, -7.0, -6.0, -12.0, -10.0, -8.0, -7.0, -5.0, -4.0,
        ];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &profit)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "k1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![0, 1, 2, 3, 4, 5].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
            },
            ConstraintRow {
                name: "k2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![6, 7, 8, 9, 10, 11].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            },
            ConstraintRow {
                name: "link1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![0, 2, 4, 6, 8, 10].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
            ConstraintRow {
                name: "link2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![1, 3, 5, 7, 9, 11].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "lns_capture_mip".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let path = temp_snapshot_path("solve_lns_hook");
        let _ = fs::remove_file(&path);
        let toggles = SolverToggles::from_disable_csv("cuts").unwrap_or_default();
        let cfg = SolveConfig {
            time_limit_s: 10.0,
            threads: 1,
            seed: 42,
            toggles,
            capture: SnapshotCaptureConfig {
                lns_snapshot: Some(path.clone()),
                num_fail_snapshot: None,
            },
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(path.exists(), "LNS snapshot should have been captured");
        let loaded = LnsStateSnapshot::load_json(&path);
        let _ = fs::remove_file(&path);
        assert!(
            loaded.is_ok(),
            "captured LNS snapshot failed to load: {loaded:?}"
        );
        if let Ok(snap) = loaded {
            assert_eq!(snap.schema_version, REPLAY_SCHEMA_VERSION);
            assert_eq!(snap.seed, 42);
            let rebuilt = snap.to_mip_problem();
            assert_eq!(snap.incumbent_primal.len(), rebuilt.num_vars());
            assert_eq!(snap.lp_primal.len(), rebuilt.num_vars());
            assert!(snap.incumbent_obj.is_finite());
            assert!(snap.dual_bound.is_finite());
            assert!(snap.cutoff.is_some());
        }
    }
}
