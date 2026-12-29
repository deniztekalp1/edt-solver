//! Sparse Revised Dual Simplex LP engine with Ruiz equilibration and basis warm-starting.

pub mod barrier;
mod barrier_std;
mod barrier_step;
pub mod basis_compact;
pub mod cholesky;
mod cholesky_sym;
mod crash;
pub mod crossover;
mod dual_feas;
pub mod dual_simplex;
mod farkas_cert;
mod leaving_row;
pub mod lu;
pub(crate) mod lu_adaptive;
pub(crate) mod lu_arena;
pub mod model;
mod pricing;
pub mod probe;
mod ratio_test;
pub(crate) mod safe_dual;
mod safe_dual_csr;

pub use basis_compact::{NodeBasis, PackedBasis, remap_basis_to_epoch};
pub use crossover::solve_lp_barrier_with_crossover;
pub(crate) use crossover::solve_lp_barrier_with_crossover_profiled;
pub use dual_simplex::DualSimplexSolver;
pub use model::ScaledLpModel;
pub use probe::{LpProbeOutcome, ProbeParentSnapshot};
pub(crate) use safe_dual::{
    SafeDualInput, add_directed, clamp_row_dual, compute_safe_dual_bound,
    compute_unscaled_rc_and_safe_dual_stats, term_bound_down, try_recover_safe_dual,
};

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::problem::{MipProblem, ObjSense, RowSense};
use crate::stats::LpTelemetry;
use crate::types::ExactLpDual;

/// Root LP algorithm selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LpMethod {
    #[default]
    Auto,
    DualSimplex,
    Barrier,
}

/// Unpacked view of a [`VarStatus`] for exhaustive pattern matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarStatusKind {
    /// Basic at position `pos` in `0..num_rows`.
    Basic(usize),
    /// Nonbasic at its finite lower bound.
    AtLower,
    /// Nonbasic at its finite upper bound.
    AtUpper,
    /// Nonbasic fixed (`lb == ub`).
    Fixed,
    /// Nonbasic free variable fixed at `0.0` (`lb = -inf, ub = +inf`).
    Zero,
}

/// Compact 4-byte status of a variable (structural or logical) in a simplex basis.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct VarStatus(u32);

const _: () = assert!(size_of::<VarStatus>() == 4);

impl VarStatus {
    const FIXED_TAG: u32 = u32::MAX - 3;
    const AT_LOWER_TAG: u32 = u32::MAX - 2;
    const AT_UPPER_TAG: u32 = u32::MAX - 1;
    const ZERO_TAG: u32 = u32::MAX;

    /// Maximum representable zero-based basis position (`u32::MAX - 4`).
    pub const MAX_BASIC_POS: usize = (Self::FIXED_TAG - 1) as usize;
    /// Maximum number of basis rows representable by [`VarStatus`] (`u32::MAX - 3`).
    pub const MAX_BASIS_ROWS: usize = Self::FIXED_TAG as usize;

    /// Nonbasic at its finite lower bound.
    pub const AT_LOWER: Self = Self(Self::AT_LOWER_TAG);
    /// Nonbasic at its finite upper bound.
    pub const AT_UPPER: Self = Self(Self::AT_UPPER_TAG);
    /// Nonbasic fixed (`lb == ub`).
    pub const FIXED: Self = Self(Self::FIXED_TAG);
    /// Nonbasic free variable fixed at `0.0` (`lb = -inf, ub = +inf`).
    pub const ZERO: Self = Self(Self::ZERO_TAG);

    /// Constructs a basic status at `pos`, returning `None` if `pos > Self::MAX_BASIC_POS`.
    #[inline]
    #[must_use]
    pub const fn try_basic(pos: usize) -> Option<Self> {
        if pos <= Self::MAX_BASIC_POS {
            Some(Self(pos as u32))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn basic(pos: usize) -> Self {
        debug_assert!(
            pos <= Self::MAX_BASIC_POS,
            "basis position {pos} exceeds VarStatus::MAX_BASIC_POS ({})",
            Self::MAX_BASIC_POS
        );
        Self(pos as u32)
    }

    /// Returns `true` if this variable is basic.
    #[inline]
    #[must_use]
    pub const fn is_basic(self) -> bool {
        self.0 < Self::FIXED_TAG
    }

    /// Returns `true` if this variable is nonbasic and movable (`AtLower`, `AtUpper`, or `Zero`).
    #[inline]
    #[must_use]
    pub const fn is_nb_active(self) -> bool {
        self.0 > Self::FIXED_TAG
    }

    /// Returns the zero-based basis position if this variable is basic.
    #[inline]
    #[must_use]
    pub const fn basic_pos(self) -> Option<usize> {
        if self.0 < Self::FIXED_TAG {
            Some(self.0 as usize)
        } else {
            None
        }
    }

    /// Unpacks into [`VarStatusKind`] for exhaustive pattern matching.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> VarStatusKind {
        match self.0 {
            Self::AT_LOWER_TAG => VarStatusKind::AtLower,
            Self::AT_UPPER_TAG => VarStatusKind::AtUpper,
            Self::FIXED_TAG => VarStatusKind::Fixed,
            Self::ZERO_TAG => VarStatusKind::Zero,
            pos => VarStatusKind::Basic(pos as usize),
        }
    }
}

impl std::fmt::Debug for VarStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.kind().fmt(f)
    }
}

/// Reusable simplex basis for warm-starting child B&B nodes and cutting-plane rounds.
#[derive(Debug, Clone)]
pub struct Basis {
    /// Variable index (`0..num_cols + num_rows`) at each basis position `0..num_rows`.
    pub basic_vars: Vec<usize>,
    /// Status of every structural (`0..num_cols`) and logical (`num_cols..num_cols+num_rows`) var.
    pub var_status: Vec<VarStatus>,
    /// Optional dual steepest-edge weights for warm-starting.
    pub dse_weights: Option<Vec<f64>>,
}

impl Basis {
    /// Constructs the initial all-logical basis (`B = -I`).
    ///
    /// # Panics
    ///
    /// Panics if `num_rows > VarStatus::MAX_BASIS_ROWS`.
    #[must_use]
    pub fn all_logical(
        num_cols: usize,
        num_rows: usize,
        lb: &[f64],
        ub: &[f64],
        obj: &[f64],
    ) -> Self {
        assert!(
            num_rows <= VarStatus::MAX_BASIS_ROWS,
            "basis row count {num_rows} exceeds VarStatus::MAX_BASIS_ROWS ({})",
            VarStatus::MAX_BASIS_ROWS
        );
        let total = num_cols + num_rows;
        let mut var_status = Vec::with_capacity(total);
        for j in 0..num_cols {
            var_status.push(default_nonbasic_status(lb[j], ub[j], obj[j]));
        }
        let mut basic_vars = Vec::with_capacity(num_rows);
        for i in 0..num_rows {
            basic_vars.push(num_cols + i);
            var_status.push(VarStatus::basic(i));
        }
        Self {
            basic_vars,
            var_status,
            dse_weights: Some(vec![1.0; num_rows]),
        }
    }

    /// Extends an existing basis after appending `extra_rows` new constraints (e.g., cuts).
    ///
    /// Appended logical variables enter the basis as `-I` rows, which preserves dual feasibility.
    ///
    /// # Panics
    ///
    /// Panics if `self.basic_vars.len() + extra_rows` overflows or exceeds `VarStatus::MAX_BASIS_ROWS`.
    pub fn extend_for_new_rows(&mut self, old_num_cols: usize, extra_rows: usize) {
        let old_num_rows = self.basic_vars.len();
        assert!(
            old_num_rows
                .checked_add(extra_rows)
                .is_some_and(|n| n <= VarStatus::MAX_BASIS_ROWS),
            "basis row count exceeds VarStatus::MAX_BASIS_ROWS ({})",
            VarStatus::MAX_BASIS_ROWS
        );
        for k in 0..extra_rows {
            let pos = old_num_rows + k;
            let var_idx = old_num_cols + pos;
            self.basic_vars.push(var_idx);
            self.var_status.push(VarStatus::basic(pos));
            if let Some(ref mut w) = self.dse_weights {
                w.push(1.0);
            }
        }
    }
}

/// Picks a sensible nonbasic status for variable with bounds `[l, u]` and reduced cost `d`.
#[must_use]
pub fn default_nonbasic_status(l: f64, u: f64, d: f64) -> VarStatus {
    let l_fin = l.is_finite();
    let u_fin = u.is_finite();
    if l_fin && u_fin {
        if (u - l).abs() <= 1e-12 {
            VarStatus::FIXED
        } else if d < 0.0 {
            VarStatus::AT_UPPER
        } else {
            VarStatus::AT_LOWER
        }
    } else if l_fin {
        VarStatus::AT_LOWER
    } else if u_fin {
        VarStatus::AT_UPPER
    } else {
        VarStatus::ZERO
    }
}

/// LP termination status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    Optimal,
    DualCutoff,
    Infeasible,
    Unbounded,
    IterationLimit,
    TimeLimit,
    NumericalError,
}

/// Configuration for a single LP solve.
#[derive(Debug, Clone)]
pub struct LpConfig {
    pub max_iters: u64,
    pub time_limit_s: f64,
    pub seed: u64,
    pub primal_tol: f64,
    pub dual_tol: f64,
    pub use_scaling: bool,
    /// Optional dual objective cutoff (in minimization canonical form) for early pruning.
    pub dual_obj_cutoff: Option<f64>,
    /// Optional cooperative cancellation flag for concurrent root LP races.
    pub cancel_flag: Option<Arc<AtomicBool>>,
    /// Attempt cheap dual-certificate recovery before rebuilding LU for safe dual bounds.
    pub recover_safe_dual_before_refactor: bool,
    /// Skip Neumaier-Shcherbina safe dual certification (ONLY for non-certifying primal heuristics).
    pub skip_safe_dual: bool,
}

impl Default for LpConfig {
    fn default() -> Self {
        Self {
            max_iters: 200_000,
            time_limit_s: 60.0,
            seed: 42,
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            use_scaling: true,
            dual_obj_cutoff: None,
            cancel_flag: None,
            recover_safe_dual_before_refactor: false,
            skip_safe_dual: false,
        }
    }
}

/// Solution returned by the LP engine.
#[derive(Debug, Clone)]
pub struct LpSolution {
    pub status: LpStatus,
    /// Objective value in the original problem's sense (and including `obj_offset`).
    pub obj_value: f64,
    /// Verified safe dual bound in the original problem's sense (Neumaier-Shcherbina).
    pub safe_dual_bound: Option<ExactLpDual>,
    /// Structural variable values (`len == num_cols`) in unscaled space.
    pub primal: Vec<f64>,
    /// Dual multipliers for LP rows (`len == num_rows`) in minimization form.
    pub row_duals: Vec<f64>,
    /// Reduced costs for structural variables (`len == num_cols`) in minimization form.
    pub reduced_costs: Vec<f64>,
    /// Final basis (suitable for warm-starting child nodes or cut rounds).
    pub basis: Basis,
    /// Optional exact Farkas infeasibility proof ray `y` (sparse unscaled `(row_idx, y_r)`)
    /// when `status == LpStatus::Infeasible` from Dual Phase II:
    /// satisfies `y^T A x <= sum_{y_r > 0} y_r rhs_r + sum_{y_r < 0} y_r lhs_r` globally.
    pub farkas_ray: Option<Vec<(usize, f64)>>,
    /// Total simplex iterations performed (Phase I + Phase II).
    pub iters: u64,
    /// Low-overhead counters and timings recorded during this LP solve.
    pub telemetry: LpTelemetry,
}

/// Completed LP solution paired with an optional matching [`DualSimplexSolver`].
#[derive(Debug)]
pub struct ReusableLp {
    pub solver: Option<DualSimplexSolver>,
    pub solution: LpSolution,
}

impl ReusableLp {
    #[must_use]
    pub const fn new(solver: Option<DualSimplexSolver>, solution: LpSolution) -> Self {
        Self { solver, solution }
    }
}

impl LpSolution {
    pub(crate) fn trivially_infeasible(num_cols: usize, num_rows: usize, basis: Basis) -> Self {
        Self {
            status: LpStatus::Infeasible,
            obj_value: f64::INFINITY,
            safe_dual_bound: None,
            primal: vec![0.0; num_cols],
            row_duals: vec![0.0; num_rows],
            reduced_costs: vec![0.0; num_cols],
            basis,
            farkas_ray: None,
            iters: 0,
            telemetry: LpTelemetry {
                solves: 1,
                ..LpTelemetry::default()
            },
        }
    }

    pub(crate) fn zero_row_unbounded(orig_sense: ObjSense, primal: Vec<f64>, obj: &[f64]) -> Self {
        let n = obj.len();
        Self {
            status: LpStatus::Unbounded,
            obj_value: match orig_sense {
                ObjSense::Minimize => f64::NEG_INFINITY,
                ObjSense::Maximize => f64::INFINITY,
            },
            safe_dual_bound: None,
            primal,
            row_duals: Vec::new(),
            reduced_costs: obj.to_vec(),
            basis: Basis {
                basic_vars: Vec::new(),
                var_status: vec![VarStatus::ZERO; n],
                dse_weights: Some(Vec::new()),
            },
            farkas_ray: None,
            iters: 0,
            telemetry: LpTelemetry {
                solves: 1,
                ..LpTelemetry::default()
            },
        }
    }
}

/// Cumulative LP telemetry wrapper that resets to empty on [`Clone`] so cloned
/// worker solvers never double-count parent solves.
#[derive(Debug, Default)]
pub(crate) struct SolverTelemetryAcc(pub(crate) LpTelemetry);

impl Clone for SolverTelemetryAcc {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Canonical minimization LP stored in both CSC and CSR formats:
///
/// `min c^T x + obj_offset` (or negated if `orig_sense == Maximize`)
/// subject to `row_lhs <= A x <= row_rhs`, `col_lb <= x <= col_ub`.
#[derive(Debug, Clone)]
pub struct LpProblem {
    pub orig_sense: ObjSense,
    /// Objective offset in minimization canonical form (`+obj_offset` for Min, `-obj_offset` for Max).
    pub min_obj_offset: f64,
    pub num_cols: usize,
    pub num_rows: usize,
    /// Objective coefficients in minimization canonical form.
    pub obj: Vec<f64>,
    pub col_lb: Vec<f64>,
    pub col_ub: Vec<f64>,
    pub row_lhs: Vec<f64>,
    pub row_rhs: Vec<f64>,
    /// Maps LP row index back to original `MipProblem` row index (`None` for added cuts).
    pub orig_row_map: Vec<Option<usize>>,

    // Sparse matrix A in CSC format (num_cols columns).
    pub col_starts: Vec<usize>,
    pub col_rows: Vec<usize>,
    pub col_vals: Vec<f64>,

    // Sparse matrix A in CSR format (num_rows rows).
    pub row_starts: Vec<usize>,
    pub row_cols: Vec<usize>,
    pub row_vals: Vec<f64>,

    /// Set to `true` if an empty constraint row was already infeasible during construction.
    pub trivially_infeasible: bool,
}

impl LpProblem {
    /// Builds an `LpProblem` relaxation from a `MipProblem` using optional tightened bounds.
    #[must_use]
    pub fn from_mip(
        problem: &MipProblem,
        lb_override: Option<&[f64]>,
        ub_override: Option<&[f64]>,
    ) -> Self {
        let num_cols = problem.num_vars();
        let sign = match problem.obj_sense {
            ObjSense::Minimize => 1.0,
            ObjSense::Maximize => -1.0,
        };
        let min_obj_offset = sign * problem.obj_offset;
        let obj: Vec<f64> = problem.vars.iter().map(|v| sign * v.obj).collect();
        let col_lb: Vec<f64> = match lb_override {
            Some(lb) => lb.to_vec(),
            None => problem.vars.iter().map(|v| v.lb).collect(),
        };
        let col_ub: Vec<f64> = match ub_override {
            Some(ub) => ub.to_vec(),
            None => problem.vars.iter().map(|v| v.ub).collect(),
        };

        let mut row_lhs = Vec::with_capacity(problem.num_rows());
        let mut row_rhs = Vec::with_capacity(problem.num_rows());
        let mut orig_row_map = Vec::with_capacity(problem.num_rows());
        let mut row_starts = Vec::with_capacity(problem.num_rows() + 1);
        let mut row_cols = Vec::new();
        let mut row_vals = Vec::new();
        let mut trivially_infeasible = false;

        row_starts.push(0);
        for (orig_idx, row) in problem.rows.iter().enumerate() {
            if row.sense == RowSense::Free {
                continue;
            }
            // Filter exact zeros and accumulate row entries.
            let start_len = row_cols.len();
            for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
                if v != 0.0 {
                    row_cols.push(c.as_usize());
                    row_vals.push(v);
                }
            }
            if row_cols.len() == start_len {
                // Empty row: check 0 in [lhs, rhs].
                if 0.0 < row.lhs - 1e-7 || 0.0 > row.rhs + 1e-7 {
                    trivially_infeasible = true;
                }
                continue;
            }
            row_lhs.push(row.lhs);
            row_rhs.push(row.rhs);
            orig_row_map.push(Some(orig_idx));
            row_starts.push(row_cols.len());
        }

        let num_rows = row_lhs.len();
        let (col_starts, col_rows, col_vals) =
            csr_to_csc(num_rows, num_cols, &row_starts, &row_cols, &row_vals);

        Self {
            orig_sense: problem.obj_sense,
            min_obj_offset,
            num_cols,
            num_rows,
            obj,
            col_lb,
            col_ub,
            row_lhs,
            row_rhs,
            orig_row_map,
            col_starts,
            col_rows,
            col_vals,
            row_starts,
            row_cols,
            row_vals,
            trivially_infeasible,
        }
    }

    /// Converts a minimization canonical objective value back to the original problem's sense.
    #[must_use]
    pub const fn to_orig_obj(&self, min_obj: f64) -> f64 {
        match self.orig_sense {
            ObjSense::Minimize => min_obj,
            ObjSense::Maximize => -min_obj,
        }
    }

    /// Appends a new linear constraint `lhs <= sum_j vals[j] * x[cols[j]] <= rhs` (e.g., a cut).
    pub fn add_row(&mut self, cols: &[usize], vals: &[f64], lhs: f64, rhs: f64) {
        let mut nz_cols = Vec::new();
        let mut nz_vals = Vec::new();
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if v.abs() > 1e-15 {
                nz_cols.push(c);
                nz_vals.push(v);
            }
        }
        if nz_cols.is_empty() {
            if 0.0 < lhs - 1e-7 || 0.0 > rhs + 1e-7 {
                self.trivially_infeasible = true;
            }
            return;
        }
        self.row_lhs.push(lhs);
        self.row_rhs.push(rhs);
        self.orig_row_map.push(None);
        self.row_cols.extend_from_slice(&nz_cols);
        self.row_vals.extend_from_slice(&nz_vals);
        self.row_starts.push(self.row_cols.len());
        self.num_rows += 1;

        // Rebuild CSC cleanly (fast and infrequent: only once per cut round).
        let (col_starts, col_rows, col_vals) = csr_to_csc(
            self.num_rows,
            self.num_cols,
            &self.row_starts,
            &self.row_cols,
            &self.row_vals,
        );
        self.col_starts = col_starts;
        self.col_rows = col_rows;
        self.col_vals = col_vals;
    }

    /// Appends a batch of linear constraints and rebuilds CSC once.
    pub fn add_rows_batch(&mut self, rows: &[(Vec<usize>, Vec<f64>, f64, f64)]) -> usize {
        let mut added = 0usize;
        for (cols, vals, lhs, rhs) in rows {
            let start_len = self.row_cols.len();
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                if v.abs() > 1e-15 {
                    self.row_cols.push(c);
                    self.row_vals.push(v);
                }
            }
            if self.row_cols.len() == start_len {
                if 0.0 < *lhs - 1e-7 || 0.0 > *rhs + 1e-7 {
                    self.trivially_infeasible = true;
                }
                continue;
            }
            self.row_lhs.push(*lhs);
            self.row_rhs.push(*rhs);
            self.orig_row_map.push(None);
            self.row_starts.push(self.row_cols.len());
            self.num_rows += 1;
            added += 1;
        }
        if added > 0 {
            let (col_starts, col_rows, col_vals) = csr_to_csc(
                self.num_rows,
                self.num_cols,
                &self.row_starts,
                &self.row_cols,
                &self.row_vals,
            );
            self.col_starts = col_starts;
            self.col_rows = col_rows;
            self.col_vals = col_vals;
        }
        added
    }
}

/// Converts a CSR matrix (`num_rows x num_cols`) into CSC format.
#[must_use]
pub fn csr_to_csc(
    num_rows: usize,
    num_cols: usize,
    row_starts: &[usize],
    row_cols: &[usize],
    row_vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = row_vals.len();
    let mut counts = vec![0usize; num_cols];
    for &c in row_cols {
        counts[c] += 1;
    }
    let mut col_starts = vec![0usize; num_cols + 1];
    for j in 0..num_cols {
        col_starts[j + 1] = col_starts[j] + counts[j];
    }
    let mut col_rows = vec![0usize; nnz];
    let mut col_vals = vec![0.0_f64; nnz];
    let mut cursor = col_starts[..num_cols].to_vec();
    for r in 0..num_rows {
        for pos in row_starts[r]..row_starts[r + 1] {
            let c = row_cols[pos];
            let dst = cursor[c];
            col_rows[dst] = r;
            col_vals[dst] = row_vals[pos];
            cursor[c] += 1;
        }
    }
    (col_starts, col_rows, col_vals)
}

/// Solves an `LpProblem` from scratch (all-logical initial basis).
#[must_use]
pub fn solve_lp(lp: &LpProblem, config: &LpConfig) -> LpSolution {
    dual_simplex::solve_dual_simplex(lp, None, config)
}

/// Solves an `LpProblem` warm-started from an existing `Basis`.
#[must_use]
pub fn solve_lp_with_basis(lp: &LpProblem, basis: &Basis, config: &LpConfig) -> LpSolution {
    dual_simplex::solve_dual_simplex(lp, Some(basis), config)
}

#[cfg(test)]
mod tests {
    use super::{Basis, VarStatus, VarStatusKind};

    #[test]
    fn var_status_layout_and_roundtrip() {
        assert_eq!(size_of::<VarStatus>(), 4);
        assert_eq!(align_of::<VarStatus>(), 4);
        assert_eq!(VarStatus::MAX_BASIC_POS, (u32::MAX - 4) as usize);
        assert_eq!(VarStatus::MAX_BASIS_ROWS, (u32::MAX - 3) as usize);

        for pos in [0, 1, 7, 1024, VarStatus::MAX_BASIC_POS] {
            let st = VarStatus::try_basic(pos);
            assert!(st.is_some());
            if let Some(st) = st {
                assert!(st.is_basic());
                assert!(!st.is_nb_active());
                assert_eq!(st.basic_pos(), Some(pos));
                assert_eq!(st.kind(), VarStatusKind::Basic(pos));
                assert_eq!(format!("{st:?}"), format!("Basic({pos})"));
            }
        }

        assert_eq!(VarStatus::try_basic(VarStatus::MAX_BASIC_POS + 1), None);
        assert_eq!(VarStatus::try_basic(u32::MAX as usize), None);
        assert_eq!(VarStatus::try_basic(usize::MAX), None);

        let nonbasics = [
            (VarStatus::FIXED, VarStatusKind::Fixed, false, "Fixed"),
            (VarStatus::AT_LOWER, VarStatusKind::AtLower, true, "AtLower"),
            (VarStatus::AT_UPPER, VarStatusKind::AtUpper, true, "AtUpper"),
            (VarStatus::ZERO, VarStatusKind::Zero, true, "Zero"),
        ];
        for (i, &(st, kind, active, dbg)) in nonbasics.iter().enumerate() {
            assert!(!st.is_basic());
            assert_eq!(st.basic_pos(), None);
            assert_eq!(st.is_nb_active(), active);
            assert_eq!(st.kind(), kind);
            assert_eq!(format!("{st:?}"), dbg);
            for (j, &(other, _, _, _)) in nonbasics.iter().enumerate() {
                assert_eq!(st == other, i == j);
            }
        }
    }

    #[test]
    #[should_panic(expected = "exceeds VarStatus::MAX_BASIS_ROWS")]
    fn all_logical_rejects_row_count_above_max_basis_rows() {
        let _ = Basis::all_logical(0, VarStatus::MAX_BASIS_ROWS + 1, &[], &[], &[]);
    }

    #[test]
    #[should_panic(expected = "exceeds VarStatus::MAX_BASIS_ROWS")]
    fn extend_for_new_rows_rejects_overflow_above_max_basis_rows() {
        let mut basis = Basis::all_logical(1, 1, &[0.0], &[1.0], &[0.0]);
        basis.extend_for_new_rows(1, VarStatus::MAX_BASIS_ROWS);
    }
}
