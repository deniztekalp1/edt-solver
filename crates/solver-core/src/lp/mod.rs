//! Sparse Revised Dual Simplex LP engine with Ruiz equilibration and basis warm-starting.

pub mod dual_simplex;
pub mod lu;

pub use dual_simplex::DualSimplexSolver;

use crate::problem::{MipProblem, ObjSense, RowSense};
use crate::stats::LpTelemetry;
use crate::types::ExactLpDual;

/// Status of a variable (structural or logical) in a simplex basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarStatus {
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
    #[must_use]
    pub fn all_logical(
        num_cols: usize,
        num_rows: usize,
        lb: &[f64],
        ub: &[f64],
        obj: &[f64],
    ) -> Self {
        let total = num_cols + num_rows;
        let mut var_status = Vec::with_capacity(total);
        for j in 0..num_cols {
            var_status.push(default_nonbasic_status(lb[j], ub[j], obj[j]));
        }
        let mut basic_vars = Vec::with_capacity(num_rows);
        for i in 0..num_rows {
            basic_vars.push(num_cols + i);
            var_status.push(VarStatus::Basic(i));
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
    pub fn extend_for_new_rows(&mut self, old_num_cols: usize, extra_rows: usize) {
        let old_num_rows = self.basic_vars.len();
        for k in 0..extra_rows {
            let pos = old_num_rows + k;
            let var_idx = old_num_cols + pos;
            self.basic_vars.push(var_idx);
            self.var_status.push(VarStatus::Basic(pos));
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
            VarStatus::Fixed
        } else if d < 0.0 {
            VarStatus::AtUpper
        } else {
            VarStatus::AtLower
        }
    } else if l_fin {
        VarStatus::AtLower
    } else if u_fin {
        VarStatus::AtUpper
    } else {
        VarStatus::Zero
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
                var_status: vec![VarStatus::Zero; n],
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

/// Inputs for exact Neumaier-Shcherbina safe dual bounding on an unscaled LP matrix.
pub(crate) struct SafeDualInput<'a> {
    pub(crate) min_obj_offset: f64,
    pub(crate) obj: &'a [f64],
    pub(crate) col_lb: &'a [f64],
    pub(crate) col_ub: &'a [f64],
    pub(crate) row_lhs: &'a [f64],
    pub(crate) row_rhs: &'a [f64],
    pub(crate) col_starts: &'a [usize],
    pub(crate) col_rows: &'a [usize],
    pub(crate) col_vals: &'a [f64],
}

#[inline]
pub(crate) fn add_directed(a: f64, b: f64, up: bool) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    let diff = sum - a;
    let err = (a - (sum - diff)) + (b - diff);
    if up {
        if !err.is_finite() || err > 0.0 {
            sum.next_up()
        } else {
            sum
        }
    } else if !err.is_finite() || err < 0.0 {
        sum.next_down()
    } else {
        sum
    }
}

#[inline]
pub(crate) fn term_bound_down(coeff: f64, lb: f64, ub: f64) -> Option<f64> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    if !coeff.is_finite() {
        return None;
    }
    let b = if coeff > 0.0 {
        lb
    } else if coeff < 0.0 {
        ub
    } else {
        return Some(0.0);
    };
    if !b.is_finite() {
        return None;
    }
    if b == 0.0 {
        return Some(0.0);
    }
    let p = coeff * b;
    if !p.is_finite() {
        return None;
    }
    let e = coeff.mul_add(b, -p);
    let out = if p.abs() >= NORM_THRESHOLD && e >= 0.0 {
        p
    } else {
        p.next_down()
    };
    out.is_finite().then_some(out)
}

/// Clamps an unscaled row dual to exact dual feasibility on one-sided/free rows.
/// Non-finite inputs are preserved verbatim so safe dual bounding rejects them.
#[inline]
pub(crate) fn clamp_row_dual(y: f64, lhs: f64, rhs: f64) -> f64 {
    if !y.is_finite() {
        return y;
    }
    match (lhs.is_finite(), rhs.is_finite()) {
        (false, false) => 0.0,
        (false, true) => y.min(0.0),
        (true, false) => y.max(0.0),
        (true, true) => y,
    }
}

/// Computes `c_j - sum_k a_{i_k, j} * y_{i_k}` via error-free `TwoProd` + `TwoSum` accumulation,
/// returning `(point_estimate, d_lo, d_hi)` where `d_lo <= exact_rc <= d_hi`.
fn compute_reduced_cost_interval(
    obj_j: f64,
    col_rows: &[usize],
    col_vals: &[f64],
    row_duals: &[f64],
) -> Option<(f64, f64, f64)> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    let (mut sum, mut comp_lo, mut comp_hi) = (obj_j.is_finite().then_some(obj_j)?, 0.0, 0.0);
    for (&r, &a) in col_rows.iter().zip(col_vals.iter()) {
        let y = row_duals[r];
        if !a.is_finite() || !y.is_finite() {
            return None;
        }
        if a == 0.0 || y == 0.0 {
            continue;
        }
        let p = (-a) * y;
        let e_p = (-a).mul_add(y, -p);
        let s = sum + p;
        let v = s - sum;
        let e_s = (sum - (s - v)) + (p - v);
        if !p.is_finite() || !e_p.is_finite() || !s.is_finite() || !e_s.is_finite() {
            return None;
        }
        let (ep_lo, ep_hi) = if p.abs() >= NORM_THRESHOLD {
            (e_p, e_p)
        } else {
            (e_p.next_down(), e_p.next_up())
        };
        sum = s;
        comp_lo = add_directed(add_directed(comp_lo, ep_lo, false), e_s, false);
        comp_hi = add_directed(add_directed(comp_hi, ep_hi, true), e_s, true);
        if !comp_lo.is_finite() || !comp_hi.is_finite() {
            return None;
        }
    }
    let (d_lo, d_hi) = (
        add_directed(sum, comp_lo, false),
        add_directed(sum, comp_hi, true),
    );
    (d_lo.is_finite() && d_hi.is_finite()).then_some((
        sum + f64::midpoint(comp_lo, comp_hi),
        d_lo,
        d_hi,
    ))
}

/// Computes exact unscaled reduced costs and a Neumaier-Shcherbina safe dual lower bound
/// (in minimization canonical form) from already-clamped `row_duals`.
pub(crate) fn compute_unscaled_rc_and_safe_dual(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
) -> (Vec<f64>, Option<f64>) {
    let mut reduced_costs = vec![0.0_f64; input.obj.len()];
    let mut bound = want_safe_bound
        .then_some(input.min_obj_offset)
        .filter(|v| v.is_finite());
    for j in 0..input.obj.len() {
        let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
        if let Some((mid, d_lo, d_hi)) = compute_reduced_cost_interval(
            input.obj[j],
            &input.col_rows[s..e],
            &input.col_vals[s..e],
            row_duals,
        ) {
            reduced_costs[j] = mid;
            bound = bound.and_then(|b| {
                let lo = term_bound_down(d_lo, input.col_lb[j], input.col_ub[j])?;
                let hi = term_bound_down(d_hi, input.col_lb[j], input.col_ub[j])?;
                let next = add_directed(b, lo.min(hi), false);
                next.is_finite().then_some(next)
            });
        } else {
            let dot: f64 = (s..e)
                .map(|p| input.col_vals[p] * row_duals[input.col_rows[p]])
                .sum();
            reduced_costs[j] = input.obj[j] - dot;
            bound = None;
        }
    }
    for i in 0..input.row_lhs.len() {
        bound = bound.and_then(|b| {
            let t = term_bound_down(row_duals[i], input.row_lhs[i], input.row_rhs[i])?;
            let next = add_directed(b, t, false);
            next.is_finite().then_some(next)
        });
    }
    (reduced_costs, bound.filter(|v| v.is_finite()))
}
