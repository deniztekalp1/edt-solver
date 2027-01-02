//! Core Mixed-Integer Linear Program (MILP) problem representation.

use crate::index::{ColIdx, RowIdx};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Objective optimization direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ObjSense {
    #[default]
    #[serde(rename = "min", alias = "Minimize", alias = "minimize")]
    Minimize,
    #[serde(rename = "max", alias = "Maximize", alias = "maximize")]
    Maximize,
}

/// Variable integrality type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VarType {
    Continuous,
    Binary,
    Integer,
}

/// Linear constraint sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RowSense {
    /// `a^T x <= rhs` (or `lhs <= a^T x <= rhs` when ranged)
    Le,
    /// `a^T x >= lhs` (or `lhs <= a^T x <= rhs` when ranged)
    Ge,
    /// `a^T x == rhs`
    Eq,
    /// Unconstrained row (objective or free row)
    Free,
}

/// Single linear constraint row in sparse form: `lhs <= sum_j coeff_j * x_j <= rhs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintRow {
    pub name: String,
    pub sense: RowSense,
    pub lhs: f64,
    pub rhs: f64,
    pub cols: Vec<ColIdx>,
    pub vals: Vec<f64>,
}

/// Indicator constraint: `vars[bin_col] == active_val => row` (`false` = 0, `true` = 1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorConstraint {
    pub row: ConstraintRow,
    pub bin_col: ColIdx,
    pub active_val: bool,
}

/// Single decision variable (column).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Variable {
    pub name: String,
    pub var_type: VarType,
    pub lb: f64,
    pub ub: f64,
    /// Objective coefficient in minimization canonical form (already sign-adjusted if needed).
    pub obj: f64,
}

/// Canonical Mixed-Integer Linear Program (MILP).
///
/// Internally, `obj_sense` records the original sense while `vars[j].obj` and `obj_offset`
/// store the original objective coefficients so external `.sol` objectives match the MPS file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MipProblem {
    pub name: String,
    pub obj_name: String,
    pub obj_sense: ObjSense,
    pub obj_offset: f64,
    pub vars: Vec<Variable>,
    pub rows: Vec<ConstraintRow>,
    #[serde(default)]
    pub indicators: Vec<IndicatorConstraint>,
    #[serde(skip)]
    var_index: FxHashMap<String, ColIdx>,
}

/// Compact structural and numerical summary of a MILP (for `solver inspect`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemStats {
    pub name: String,
    pub obj_sense: ObjSense,
    pub num_vars: usize,
    pub num_binary: usize,
    pub num_integer: usize,
    pub num_continuous: usize,
    pub num_rows: usize,
    #[serde(default)]
    pub num_indicators: usize,
    pub num_nnz: usize,
    pub density: f64,
    pub min_abs_coeff: f64,
    pub max_abs_coeff: f64,
    pub coeff_dynamic_range: f64,
    pub num_unbounded_vars: usize,
}

impl MipProblem {
    /// Constructs a validated `MipProblem` and builds the variable lookup table.
    #[must_use]
    pub fn new(
        name: String,
        obj_name: String,
        obj_sense: ObjSense,
        obj_offset: f64,
        vars: Vec<Variable>,
        rows: Vec<ConstraintRow>,
    ) -> Self {
        let mut var_index = FxHashMap::default();
        var_index.reserve(vars.len());
        for (idx, var) in vars.iter().enumerate() {
            var_index.insert(var.name.clone(), ColIdx(idx as u32));
        }
        Self {
            name,
            obj_name,
            obj_sense,
            obj_offset,
            vars,
            rows,
            indicators: Vec::new(),
            var_index,
        }
    }

    /// Attaches indicator constraints to this problem.
    #[must_use]
    pub fn with_indicators(mut self, indicators: Vec<IndicatorConstraint>) -> Self {
        self.indicators = indicators;
        self
    }

    #[must_use]
    pub fn num_indicators(&self) -> usize {
        self.indicators.len()
    }

    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.vars.len()
    }

    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn num_nnz(&self) -> usize {
        self.rows.iter().map(|r| r.cols.len()).sum()
    }

    #[must_use]
    pub fn col_by_name(&self, name: &str) -> Option<ColIdx> {
        self.var_index.get(name).copied()
    }

    #[must_use]
    pub fn var(&self, col: ColIdx) -> &Variable {
        &self.vars[col.as_usize()]
    }

    #[must_use]
    pub fn row(&self, row: RowIdx) -> &ConstraintRow {
        &self.rows[row.as_usize()]
    }

    /// Evaluates the original objective value `sum_j obj_j * x_j + obj_offset`.
    #[must_use]
    pub fn eval_obj(&self, values: &[f64]) -> f64 {
        let mut sum = self.obj_offset;
        for (var, &val) in self.vars.iter().zip(values.iter()) {
            sum += var.obj * val;
        }
        sum
    }

    /// Computes structural and numerical conditioning statistics for diagnostics.
    #[must_use]
    pub fn stats(&self) -> ProblemStats {
        let mut num_binary = 0;
        let mut num_integer = 0;
        let mut num_continuous = 0;
        let mut num_unbounded_vars = 0;

        for var in &self.vars {
            match var.var_type {
                VarType::Binary => num_binary += 1,
                VarType::Integer => num_integer += 1,
                VarType::Continuous => num_continuous += 1,
            }
            if !var.lb.is_finite() || !var.ub.is_finite() {
                num_unbounded_vars += 1;
            }
        }

        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        let mut num_nnz = 0usize;

        for row in &self.rows {
            num_nnz += row.vals.len();
            for &v in &row.vals {
                let a = v.abs();
                if a > 0.0 {
                    min_abs = min_abs.min(a);
                    max_abs = max_abs.max(a);
                }
            }
        }

        if !min_abs.is_finite() {
            min_abs = 0.0;
        }
        let coeff_dynamic_range = if min_abs > 0.0 {
            max_abs / min_abs
        } else {
            0.0
        };
        let total_cells = self.vars.len().saturating_mul(self.rows.len());
        let density = if total_cells > 0 {
            num_nnz as f64 / total_cells as f64
        } else {
            0.0
        };

        ProblemStats {
            name: self.name.clone(),
            obj_sense: self.obj_sense,
            num_vars: self.vars.len(),
            num_binary,
            num_integer,
            num_continuous,
            num_rows: self.rows.len(),
            num_indicators: self.indicators.len(),
            num_nnz,
            density,
            min_abs_coeff: min_abs,
            max_abs_coeff: max_abs,
            coeff_dynamic_range,
            num_unbounded_vars,
        }
    }
}
