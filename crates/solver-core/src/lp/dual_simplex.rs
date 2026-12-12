//! Sparse Revised Dual Simplex LP solver.
//!
//! Features:
//! - Exact Dual Phase I via auxiliary bounded box (zero Big-M constants, handles free/unbounded vars).
//! - Dual Phase II with Dual Steepest-Edge (DSE) pricing, Harris two-pass ratio test, and
//!   Bound-Flipping Ratio Test (BFRT).
//! - Hyper-sparse BTRAN + row-wise CSR pricing for fast iterations on sparse MIPLIB instances.
//! - Exact power-of-two Ruiz equilibration scaling (zero mantissa rounding error).
//! - Deterministic cost perturbation anti-cycling with mandatory unperturbed cleanup.
//! - Neumaier-Shcherbina safe dual bounding on the unscaled, unperturbed problem.
//! - Full basis warm-starting for child B&B nodes and cutting-plane rounds.

use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::{
    Basis, LpConfig, LpProblem, LpSolution, LpStatus, VarStatus, default_nonbasic_status,
};
use std::time::Instant;

const PIVOT_TOL: f64 = 1e-9;
const ZERO_TOL: f64 = 1e-13;
const STALL_PERTURB_THRESHOLD: u64 = 45;
const MAX_REFACTOR_FREQ: usize = 72;

/// Power-of-two Ruiz row/column scaling factors (`A_hat = R A C`).
#[derive(Debug, Clone)]
struct Scaling {
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
}

impl Scaling {
    fn identity(num_rows: usize, num_cols: usize) -> Self {
        Self {
            row_scale: vec![1.0; num_rows],
            col_scale: vec![1.0; num_cols],
        }
    }

    fn compute(lp: &LpProblem) -> Self {
        let m = lp.num_rows;
        let n = lp.num_cols;
        if m == 0 || n == 0 {
            return Self::identity(m, n);
        }

        // Check dynamic range before scaling: skip if already well-conditioned.
        let mut min_a = f64::INFINITY;
        let mut max_a = 0.0_f64;
        for &v in &lp.row_vals {
            let a = v.abs();
            if a > 0.0 {
                min_a = min_a.min(a);
                max_a = max_a.max(a);
            }
        }
        if max_a <= 0.0 || (max_a / min_a <= 16.0 && (0.125..=16.0).contains(&max_a)) {
            return Self::identity(m, n);
        }

        let mut row_scale = vec![1.0_f64; m];
        let mut col_scale = vec![1.0_f64; n];

        for _pass in 0..8 {
            let mut max_change = 1.0_f64;

            // Row scaling: equilibrate row infinity norms.
            for r in 0..m {
                let mut r_max = 0.0_f64;
                for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                    let c = lp.row_cols[pos];
                    let v = (lp.row_vals[pos] * row_scale[r] * col_scale[c]).abs();
                    r_max = r_max.max(v);
                }
                if r_max > 1e-15 {
                    let s = round_pow2(1.0 / r_max.sqrt());
                    let next = clamp_pow2(row_scale[r] * s);
                    let ratio = (next / row_scale[r]).max(row_scale[r] / next);
                    max_change = max_change.max(ratio);
                    row_scale[r] = next;
                }
            }

            // Column scaling: equilibrate column infinity norms.
            for c in 0..n {
                let mut c_max = 0.0_f64;
                for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
                    let r = lp.col_rows[pos];
                    let v = (lp.col_vals[pos] * row_scale[r] * col_scale[c]).abs();
                    c_max = c_max.max(v);
                }
                if c_max > 1e-15 {
                    let s = round_pow2(1.0 / c_max.sqrt());
                    let next = clamp_pow2(col_scale[c] * s);
                    let ratio = (next / col_scale[c]).max(col_scale[c] / next);
                    max_change = max_change.max(ratio);
                    col_scale[c] = next;
                }
            }

            if max_change <= 1.01 {
                break;
            }
        }

        Self {
            row_scale,
            col_scale,
        }
    }
}

fn round_pow2(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log2().round().clamp(-24.0, 24.0) as i32;
    2.0_f64.powi(exp)
}

fn clamp_pow2(x: f64) -> f64 {
    let exp = x.log2().round().clamp(-20.0, 20.0) as i32;
    2.0_f64.powi(exp)
}

/// Internal scaled LP working state for the dual simplex engine.
struct DualWork<'a> {
    orig_lp: &'a LpProblem,
    scaling: Scaling,
    num_cols: usize,
    num_rows: usize,
    total_vars: usize,

    // Scaled matrix A_hat in CSC and CSR.
    col_starts: Vec<usize>,
    col_rows: Vec<usize>,
    col_vals: Vec<f64>,
    row_starts: Vec<usize>,
    row_cols: Vec<usize>,
    row_vals: Vec<f64>,

    // Scaled bounds and costs for all `total_vars = num_cols + num_rows` variables.
    lb: Vec<f64>,
    ub: Vec<f64>,
    cost: Vec<f64>,
    max_abs_cost: f64,

    // Active basis and primal/dual state.
    basic_vars: Vec<usize>,
    var_status: Vec<VarStatus>,
    x_basic: Vec<f64>,
    dual_y: Vec<f64>,
    reduced_costs: Vec<f64>,
    dse_weights: Vec<f64>,

    // Basis factorization and reusable scratch buffers.
    factor: BasisFactor,
    rho: SparseVec,
    rho_pairs: Vec<(usize, f64)>,
    alpha_q: SparseVec,
    tau: SparseVec,
    tau_dense: Vec<f64>,
    flip_rhs: Vec<f64>,
    row_alpha_vals: Vec<f64>,
    row_alpha_idx: Vec<usize>,
    row_alpha_mark: Vec<u32>,
    row_alpha_stamp: u32,
    candidates: Vec<RatioCandidate>,

    // Anti-cycling / telemetry state.
    iters: u64,
    rng_state: u64,
    start_time: Instant,
    config: &'a LpConfig,
}

#[derive(Debug, Clone, Copy)]
struct RatioCandidate {
    var: usize,
    abs_alpha: f64,
    ratio: f64,
    harris_ratio: f64,
    is_free: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhaseResult {
    Optimal,
    Infeasible,
    DualCutoff,
    IterationLimit,
    TimeLimit,
    NumericalError,
}

/// Entry point for the Revised Dual Simplex LP solver.
#[must_use]
pub fn solve_dual_simplex(
    lp: &LpProblem,
    initial_basis: Option<&Basis>,
    config: &LpConfig,
) -> LpSolution {
    let start_time = Instant::now();
    let n = lp.num_cols;
    let m = lp.num_rows;

    // Fast path: empty infeasible row or variable lb > ub.
    if lp.trivially_infeasible || has_infeasible_bounds(lp) {
        let basis = initial_basis
            .cloned()
            .unwrap_or_else(|| Basis::all_logical(n, m, &lp.col_lb, &lp.col_ub, &lp.obj));
        return LpSolution {
            status: LpStatus::Infeasible,
            obj_value: f64::INFINITY,
            safe_dual_bound: None,
            primal: vec![0.0; n],
            row_duals: vec![0.0; m],
            reduced_costs: vec![0.0; n],
            basis,
            iters: 0,
        };
    }

    // Fast path: zero constraint rows.
    if m == 0 {
        return solve_zero_row_lp(lp);
    }

    let scaling = if config.use_scaling {
        Scaling::compute(lp)
    } else {
        Scaling::identity(m, n)
    };

    let mut work = DualWork::new(lp, scaling, initial_basis, config, start_time);
    work.solve()
}

fn has_infeasible_bounds(lp: &LpProblem) -> bool {
    for j in 0..lp.num_cols {
        if lp.col_lb[j] > lp.col_ub[j] + 1e-9 {
            return true;
        }
    }
    for i in 0..lp.num_rows {
        if lp.row_lhs[i] > lp.row_rhs[i] + 1e-9 {
            return true;
        }
    }
    false
}

fn solve_zero_row_lp(lp: &LpProblem) -> LpSolution {
    let n = lp.num_cols;
    let mut primal = vec![0.0; n];
    let mut var_status = Vec::with_capacity(n);
    let mut min_obj = lp.min_obj_offset;

    for j in 0..n {
        let l = lp.col_lb[j];
        let u = lp.col_ub[j];
        let c = lp.obj[j];
        if c > 1e-12 {
            if !l.is_finite() {
                return LpSolution {
                    status: LpStatus::Unbounded,
                    obj_value: lp.to_orig_obj(f64::NEG_INFINITY),
                    safe_dual_bound: None,
                    primal,
                    row_duals: Vec::new(),
                    reduced_costs: lp.obj.clone(),
                    basis: Basis {
                        basic_vars: Vec::new(),
                        var_status: vec![VarStatus::Zero; n],
                        dse_weights: Some(Vec::new()),
                    },
                    iters: 0,
                };
            }
            primal[j] = l;
            var_status.push(if (u - l).abs() <= 1e-12 {
                VarStatus::Fixed
            } else {
                VarStatus::AtLower
            });
            min_obj += c * l;
        } else if c < -1e-12 {
            if !u.is_finite() {
                return LpSolution {
                    status: LpStatus::Unbounded,
                    obj_value: lp.to_orig_obj(f64::NEG_INFINITY),
                    safe_dual_bound: None,
                    primal,
                    row_duals: Vec::new(),
                    reduced_costs: lp.obj.clone(),
                    basis: Basis {
                        basic_vars: Vec::new(),
                        var_status: vec![VarStatus::Zero; n],
                        dse_weights: Some(Vec::new()),
                    },
                    iters: 0,
                };
            }
            primal[j] = u;
            var_status.push(if (u - l).abs() <= 1e-12 {
                VarStatus::Fixed
            } else {
                VarStatus::AtUpper
            });
            min_obj += c * u;
        } else if l.is_finite() {
            primal[j] = l;
            var_status.push(if (u - l).abs() <= 1e-12 {
                VarStatus::Fixed
            } else {
                VarStatus::AtLower
            });
        } else if u.is_finite() {
            primal[j] = u;
            var_status.push(VarStatus::AtUpper);
        } else {
            primal[j] = 0.0;
            var_status.push(VarStatus::Zero);
        }
    }

    let orig_obj = lp.to_orig_obj(min_obj);
    LpSolution {
        status: LpStatus::Optimal,
        obj_value: orig_obj,
        safe_dual_bound: Some(orig_obj),
        primal,
        row_duals: Vec::new(),
        reduced_costs: lp.obj.clone(),
        basis: Basis {
            basic_vars: Vec::new(),
            var_status,
            dse_weights: Some(Vec::new()),
        },
        iters: 0,
    }
}

impl<'a> DualWork<'a> {
    fn new(
        lp: &'a LpProblem,
        scaling: Scaling,
        initial_basis: Option<&Basis>,
        config: &'a LpConfig,
        start_time: Instant,
    ) -> Self {
        let n = lp.num_cols;
        let m = lp.num_rows;
        let total = n + m;

        // Build scaled CSC and CSR matrices.
        let mut col_vals = Vec::with_capacity(lp.col_vals.len());
        for c in 0..n {
            let cs = scaling.col_scale[c];
            for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
                let r = lp.col_rows[pos];
                col_vals.push(lp.col_vals[pos] * scaling.row_scale[r] * cs);
            }
        }
        let mut row_vals = Vec::with_capacity(lp.row_vals.len());
        for r in 0..m {
            let rs = scaling.row_scale[r];
            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                let c = lp.row_cols[pos];
                row_vals.push(lp.row_vals[pos] * rs * scaling.col_scale[c]);
            }
        }

        // Build scaled bounds and costs for structural + logical variables.
        let mut lb = Vec::with_capacity(total);
        let mut ub = Vec::with_capacity(total);
        let mut cost = Vec::with_capacity(total);
        let mut max_abs_cost = 1.0_f64;

        for j in 0..n {
            let cs = scaling.col_scale[j];
            lb.push(scale_bound(lp.col_lb[j], 1.0 / cs));
            ub.push(scale_bound(lp.col_ub[j], 1.0 / cs));
            let c = lp.obj[j] * cs;
            max_abs_cost = max_abs_cost.max(c.abs());
            cost.push(c);
        }
        for i in 0..m {
            let rs = scaling.row_scale[i];
            lb.push(scale_bound(lp.row_lhs[i], rs));
            ub.push(scale_bound(lp.row_rhs[i], rs));
            cost.push(0.0);
        }

        let (basic_vars, var_status, dse_weights) = match initial_basis {
            Some(b) if b.basic_vars.len() == m && b.var_status.len() == total => {
                let w = b
                    .dse_weights
                    .as_ref()
                    .filter(|v| v.len() == m)
                    .cloned()
                    .unwrap_or_else(|| vec![1.0; m]);
                (b.basic_vars.clone(), b.var_status.clone(), w)
            }
            _ => {
                let b = Basis::all_logical(n, m, &lb[..n], &ub[..n], &cost[..n]);
                (b.basic_vars, b.var_status, vec![1.0; m])
            }
        };

        let rng_state = config.seed ^ 0x9E37_79B9_7F4A_7C15;
        let rng_state = if rng_state == 0 { 1 } else { rng_state };

        Self {
            orig_lp: lp,
            scaling,
            num_cols: n,
            num_rows: m,
            total_vars: total,
            col_starts: lp.col_starts.clone(),
            col_rows: lp.col_rows.clone(),
            col_vals,
            row_starts: lp.row_starts.clone(),
            row_cols: lp.row_cols.clone(),
            row_vals,
            lb,
            ub,
            cost,
            max_abs_cost,
            basic_vars,
            var_status,
            x_basic: vec![0.0; m],
            dual_y: vec![0.0; m],
            reduced_costs: vec![0.0; total],
            dse_weights,
            factor: BasisFactor::new(m),
            rho: SparseVec::default(),
            rho_pairs: Vec::new(),
            alpha_q: SparseVec::default(),
            tau: SparseVec::default(),
            tau_dense: vec![0.0; m],
            flip_rhs: vec![0.0; m],
            row_alpha_vals: vec![0.0; total],
            row_alpha_idx: Vec::new(),
            row_alpha_mark: vec![0; total],
            row_alpha_stamp: 1,
            candidates: Vec::new(),
            iters: 0,
            rng_state,
            start_time,
            config,
        }
    }

    fn solve(&mut self) -> LpSolution {
        // Factorize initial basis (repairing singularity if warm-start basis is broken).
        self.refactorize_and_recompute(true);

        // Fix nonbasic statuses for double-bounded variables to match reduced cost signs.
        self.align_nonbasic_statuses();

        // Check if Dual Phase I is required.
        let dual_tol_scaled = self.dual_tol();
        if self.max_dual_infeas() > dual_tol_scaled {
            let phase1_status = self.run_dual_phase_i();
            match phase1_status {
                PhaseResult::Optimal => {}
                PhaseResult::IterationLimit => {
                    return self.build_solution(LpStatus::IterationLimit);
                }
                PhaseResult::TimeLimit => return self.build_solution(LpStatus::TimeLimit),
                PhaseResult::NumericalError => {
                    return self.build_solution(LpStatus::NumericalError);
                }
                PhaseResult::Infeasible | PhaseResult::DualCutoff => {
                    // Dual infeasible: distinguish Primal Infeasible vs Unbounded using c = 0.
                    return self.resolve_dual_infeasible();
                }
            }
        }

        // Recompute primal basic values on the true bounds and run Dual Phase II.
        self.recompute_primal();
        let cutoff = self.config.dual_obj_cutoff;
        let phase2_res = self.run_dual_phase_ii(true, cutoff);

        match phase2_res {
            PhaseResult::Optimal => self.build_solution(LpStatus::Optimal),
            PhaseResult::Infeasible => self.build_solution(LpStatus::Infeasible),
            PhaseResult::DualCutoff => {
                // Return Optimal-style dual bound (safe dual bound exceeds cutoff).
                self.build_solution(LpStatus::Optimal)
            }
            PhaseResult::IterationLimit => self.build_solution(LpStatus::IterationLimit),
            PhaseResult::TimeLimit => self.build_solution(LpStatus::TimeLimit),
            PhaseResult::NumericalError => self.build_solution(LpStatus::NumericalError),
        }
    }

    /// Exact Dual Phase I using auxiliary box bounds `[-1, 1]` so the Phase I LP is
    /// always feasible and bounded, with optimal objective 0 iff a dual-feasible basis exists.
    fn run_dual_phase_i(&mut self) -> PhaseResult {
        let orig_lb = self.lb.clone();
        let orig_ub = self.ub.clone();

        for v in 0..self.total_vars {
            let l_fin = orig_lb[v].is_finite();
            let u_fin = orig_ub[v].is_finite();
            let (pl, pu) = match (l_fin, u_fin) {
                (true, true) => (0.0, 0.0),
                (true, false) => (0.0, 1.0),
                (false, true) => (-1.0, 0.0),
                (false, false) => (-1.0, 1.0),
            };
            self.lb[v] = pl;
            self.ub[v] = pu;
        }

        self.align_nonbasic_statuses();
        self.recompute_primal();

        let res = self.run_dual_phase_ii(true, None);

        // Restore original bounds regardless of Phase I outcome.
        self.lb = orig_lb;
        self.ub = orig_ub;

        match res {
            PhaseResult::IterationLimit | PhaseResult::TimeLimit | PhaseResult::NumericalError => {
                return res;
            }
            _ => {}
        }

        // Recompute exact duals and check dual feasibility on original bounds.
        self.refactorize_and_recompute(false);
        self.align_nonbasic_statuses();
        let max_d_inf = self.max_dual_infeas();
        if max_d_inf <= self.dual_tol() * 100.0 {
            PhaseResult::Optimal
        } else {
            // Dual infeasible!
            PhaseResult::Infeasible
        }
    }

    /// Resolves a dual-infeasible LP by solving with `c = 0` to distinguish
    /// Primal Infeasible from Unbounded.
    fn resolve_dual_infeasible(&mut self) -> LpSolution {
        let saved_cost = self.cost.clone();
        self.cost.fill(0.0);
        self.max_abs_cost = 1.0;

        // With c = 0, every basis is dual feasible with d = 0.
        self.dual_y.fill(0.0);
        self.reduced_costs.fill(0.0);
        for v in 0..self.total_vars {
            if !matches!(self.var_status[v], VarStatus::Basic(_)) {
                self.var_status[v] = default_nonbasic_status(self.lb[v], self.ub[v], 0.0);
            }
        }
        self.recompute_primal();

        let res = self.run_dual_phase_ii(false, None);
        self.cost = saved_cost;

        match res {
            PhaseResult::Optimal => self.build_solution(LpStatus::Unbounded),
            PhaseResult::Infeasible => self.build_solution(LpStatus::Infeasible),
            PhaseResult::IterationLimit => self.build_solution(LpStatus::IterationLimit),
            PhaseResult::TimeLimit => self.build_solution(LpStatus::TimeLimit),
            _ => self.build_solution(LpStatus::NumericalError),
        }
    }

    /// Runs Dual Simplex Phase II on the current `lb`, `ub`, `cost`.
    #[allow(clippy::too_many_lines)]
    fn run_dual_phase_ii(&mut self, allow_perturb: bool, dual_cutoff: Option<f64>) -> PhaseResult {
        let m = self.num_rows;
        let refactor_freq = (m / 3).clamp(32, MAX_REFACTOR_FREQ);
        let mut stall_iters = 0u64;
        let mut perturbed = false;
        let mut saved_cost: Option<Vec<f64>> = None;
        let mut cur_obj = self.current_min_obj();
        let mut cleanup_attempts = 0u32;

        loop {
            if self.iters >= self.config.max_iters {
                if let Some(orig_c) = saved_cost {
                    self.cost = orig_c;
                }
                return PhaseResult::IterationLimit;
            }
            if self.iters.is_multiple_of(128)
                && self.start_time.elapsed().as_secs_f64() >= self.config.time_limit_s
            {
                if let Some(orig_c) = saved_cost {
                    self.cost = orig_c;
                }
                return PhaseResult::TimeLimit;
            }

            // Early dual cutoff pruning (only when unperturbed and dual feasible).
            if !perturbed
                && let Some(cut) = dual_cutoff
                && self.iters.is_multiple_of(16)
                && cur_obj > cut + 1e-6 * (1.0 + cut.abs())
            {
                // Verify with fresh refactorization before pruning.
                self.refactorize_and_recompute(false);
                cur_obj = self.current_min_obj();
                if self.max_dual_infeas() <= self.dual_tol() * 10.0
                    && cur_obj > cut + 1e-6 * (1.0 + cut.abs())
                {
                    return PhaseResult::DualCutoff;
                }
            }

            // 1. Dual pricing: pick leaving basic row `p` with largest scaled violation^2 / dse[p].
            let leaving = self.select_leaving_row();
            let Some((p, leaving_sign, violation)) = leaving else {
                // Candidate primal optimality: verify with fresh factorization and unperturbed costs.
                if perturbed {
                    if let Some(orig_c) = saved_cost.take() {
                        self.cost = orig_c;
                    }
                    perturbed = false;
                    stall_iters = 0;
                    self.refactorize_and_recompute(false);
                    self.align_nonbasic_statuses();
                    // If unperturbing created dual infeasibility on unbounded vars, repair via Phase I.
                    if self.max_dual_infeas() > self.dual_tol() * 20.0 {
                        if cleanup_attempts >= 2 {
                            return PhaseResult::NumericalError;
                        }
                        cleanup_attempts += 1;
                        let p1 = self.run_dual_phase_i();
                        if p1 != PhaseResult::Optimal {
                            return p1;
                        }
                    }
                    self.recompute_primal();
                    cur_obj = self.current_min_obj();
                    continue;
                }

                if self.factor.num_etas() > 0 {
                    self.refactorize_and_recompute(false);
                    cur_obj = self.current_min_obj();
                    // Re-check primal feasibility after clean recomputation.
                    if self.select_leaving_row().is_some() {
                        continue;
                    }
                }
                return PhaseResult::Optimal;
            };

            // 2. BTRAN: compute rho = B^{-T} e_p.
            self.factor.btran_unit(p, &mut self.rho);

            // 3. Row-wise sparse pricing: compute alpha_p = rho^T N over nonzero rows of rho.
            self.compute_pivot_row();

            // 4. Dual ratio test (Harris two-pass + Bound-Flipping Ratio Test).
            let Some((q, alpha_pq, flips)) =
                self.dual_ratio_test(leaving_sign, violation, perturbed)
            else {
                // Candidate primal infeasibility: verify with fresh factorization before concluding.
                if self.factor.num_etas() > 0 {
                    self.refactorize_and_recompute(false);
                    cur_obj = self.current_min_obj();
                    continue;
                }
                if perturbed {
                    if let Some(orig_c) = saved_cost.take() {
                        self.cost = orig_c;
                    }
                    perturbed = false;
                    self.refactorize_and_recompute(false);
                    self.align_nonbasic_statuses();
                    self.recompute_primal();
                    cur_obj = self.current_min_obj();
                    continue;
                }
                return PhaseResult::Infeasible;
            };

            // 5. FTRAN: compute alpha_q = B^{-1} a_q.
            self.ftran_var_col(q);

            // Check pivot consistency between FTRAN and BTRAN.
            let mut pivot_ftran = 0.0_f64;
            for (&idx, &val) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                if idx == p {
                    pivot_ftran = val;
                    break;
                }
            }
            let piv_scale = 1.0_f64.max(pivot_ftran.abs()).max(alpha_pq.abs());
            if pivot_ftran.abs() <= PIVOT_TOL || (pivot_ftran - alpha_pq).abs() > 1e-4 * piv_scale {
                if self.factor.num_etas() > 0 {
                    self.refactorize_and_recompute(false);
                    cur_obj = self.current_min_obj();
                    continue;
                }
                // Even on a fresh basis, pivot is numerically tiny: try removing perturbation or abort.
                if perturbed {
                    if let Some(orig_c) = saved_cost.take() {
                        self.cost = orig_c;
                    }
                    perturbed = false;
                    self.refactorize_and_recompute(false);
                    self.align_nonbasic_statuses();
                    self.recompute_primal();
                    cur_obj = self.current_min_obj();
                    continue;
                }
                return PhaseResult::NumericalError;
            }

            // 6. Compute tau = B^{-1} rho for exact DSE weight update (before basis update).
            self.rho_pairs.clear();
            let mut rho_norm_sq = 0.0_f64;
            for (&r, &v) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                self.rho_pairs.push((r, v));
                rho_norm_sq += v * v;
            }
            self.factor.ftran_sparse(&self.rho_pairs, &mut self.tau);

            // 7. Apply BFRT bound flips (update var_status and shift x_basic).
            if !flips.is_empty() {
                self.apply_bound_flips(&flips);
            }

            // 8. Execute basis exchange: v_p leaves to bound, q enters at position p.
            let v_p = self.basic_vars[p];
            let target_vp = if leaving_sign < 0.0 {
                self.lb[v_p]
            } else {
                self.ub[v_p]
            };
            let primal_diff = self.x_basic[p] - target_vp;
            let delta_xq = primal_diff / pivot_ftran;
            let xq_old = self.nonbasic_val(q);

            for (&idx, &val) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                if idx != p {
                    self.x_basic[idx] -= val * delta_xq;
                }
            }
            self.x_basic[p] = xq_old + delta_xq;

            // Update reduced costs and dual multipliers, clamping tiny Harris-induced wrong-sign steps to 0.
            let raw_lambda = self.reduced_costs[q] / alpha_pq;
            let lambda = if leaving_sign < 0.0 {
                raw_lambda.min(0.0)
            } else {
                raw_lambda.max(0.0)
            };
            if lambda != 0.0 {
                for &j in &self.row_alpha_idx {
                    self.reduced_costs[j] -= lambda * self.row_alpha_vals[j];
                }
                for (&r, &v) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                    self.dual_y[r] += lambda * v;
                }
            }
            self.reduced_costs[q] = 0.0;
            self.reduced_costs[v_p] = -lambda;

            // Update DSE weights using reusable dense scatter buffer.
            let inv_piv = 1.0 / pivot_ftran;
            for (&i, &v) in self.tau.indices.iter().zip(self.tau.values.iter()) {
                self.tau_dense[i] = v;
            }
            for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                if i != p {
                    let r = a_i * inv_piv;
                    self.dse_weights[i] = (self.dse_weights[i] - 2.0 * r * self.tau_dense[i]
                        + r * r * rho_norm_sq)
                        .max(1e-4);
                }
            }
            for &i in &self.tau.indices {
                self.tau_dense[i] = 0.0;
            }
            self.dse_weights[p] = (rho_norm_sq * inv_piv * inv_piv).max(1e-4);

            // Commit basis status change.
            self.basic_vars[p] = q;
            self.var_status[q] = VarStatus::Basic(p);
            self.var_status[v_p] = if (self.ub[v_p] - self.lb[v_p]).abs() <= 1e-12 {
                VarStatus::Fixed
            } else if leaving_sign < 0.0 {
                VarStatus::AtLower
            } else {
                VarStatus::AtUpper
            };

            self.iters += 1;

            // Incremental objective tracking and anti-cycling stall detection.
            let step_obj = (lambda * primal_diff).abs();
            cur_obj += step_obj;
            if step_obj <= 1e-12 * (1.0 + cur_obj.abs()) {
                stall_iters += 1;
                if allow_perturb && !perturbed && stall_iters >= STALL_PERTURB_THRESHOLD {
                    saved_cost = Some(self.cost.clone());
                    self.apply_cost_perturbation();
                    perturbed = true;
                    stall_iters = 0;
                    cur_obj = self.current_min_obj();
                } else if allow_perturb && perturbed && stall_iters >= STALL_PERTURB_THRESHOLD * 3 {
                    // Re-perturb newly zeroed reduced costs if deep degeneracy persists.
                    self.apply_cost_perturbation();
                    stall_iters = 0;
                }
            } else {
                stall_iters = 0;
            }

            // Push eta update or refactorize.
            let eta_ok = self.factor.push_eta(p, &self.alpha_q);
            if !eta_ok || self.factor.needs_refactor(refactor_freq) {
                self.refactorize_and_recompute(false);
                cur_obj = self.current_min_obj();
            }
        }
    }

    fn select_leaving_row(&self) -> Option<(usize, f64, f64)> {
        let p_tol = self.config.primal_tol;
        let mut best_p: Option<usize> = None;
        let mut best_sign = 0.0_f64;
        let mut best_viol = 0.0_f64;
        let mut best_score = 0.0_f64;

        for p in 0..self.num_rows {
            let v = self.basic_vars[p];
            let x = self.x_basic[p];
            let l = self.lb[v];
            let u = self.ub[v];
            let (viol, sign) = if x < l - p_tol {
                (l - x, -1.0)
            } else if x > u + p_tol {
                (x - u, 1.0)
            } else {
                continue;
            };
            let score = (viol * viol) / self.dse_weights[p].max(1e-4);
            if score > best_score {
                best_score = score;
                best_p = Some(p);
                best_sign = sign;
                best_viol = viol;
            }
        }

        best_p.map(|p| (p, best_sign, best_viol))
    }

    /// Computes pivot row `alpha_p[j] = rho^T a_j` for all nonbasic `j` touching `supp(rho)`.
    fn compute_pivot_row(&mut self) {
        self.row_alpha_stamp = self.row_alpha_stamp.wrapping_add(1);
        if self.row_alpha_stamp == 0 {
            self.row_alpha_mark.fill(0);
            self.row_alpha_stamp = 1;
        }
        let stamp = self.row_alpha_stamp;
        self.row_alpha_idx.clear();

        let n = self.num_cols;
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            // Structural columns touching row r via CSR.
            for pos in self.row_starts[r]..self.row_starts[r + 1] {
                let c = self.row_cols[pos];
                if matches!(self.var_status[c], VarStatus::Basic(_) | VarStatus::Fixed) {
                    continue;
                }
                let contrib = rho_r * self.row_vals[pos];
                if self.row_alpha_mark[c] == stamp {
                    self.row_alpha_vals[c] += contrib;
                } else {
                    self.row_alpha_mark[c] = stamp;
                    self.row_alpha_vals[c] = contrib;
                    self.row_alpha_idx.push(c);
                }
            }

            // Logical variable for row r has column `-e_r`, so alpha_{p, n+r} = -rho_r.
            let logical = n + r;
            if !matches!(
                self.var_status[logical],
                VarStatus::Basic(_) | VarStatus::Fixed
            ) {
                self.row_alpha_mark[logical] = stamp;
                self.row_alpha_vals[logical] = -rho_r;
                self.row_alpha_idx.push(logical);
            }
        }
    }

    /// Harris two-pass dual ratio test with Bound-Flipping Ratio Test (BFRT).
    #[allow(clippy::too_many_lines)]
    fn dual_ratio_test(
        &mut self,
        leaving_sign: f64,
        violation: f64,
        perturbed: bool,
    ) -> Option<(usize, f64, Vec<usize>)> {
        let d_tol = if perturbed {
            self.dual_tol() * 0.05
        } else {
            self.dual_tol()
        };
        self.candidates.clear();

        // Collect all dual-eligible nonbasic candidates.
        for &j in &self.row_alpha_idx {
            let alpha_pj = self.row_alpha_vals[j];
            let alpha_eff = leaving_sign * alpha_pj;
            if alpha_eff.abs() <= PIVOT_TOL {
                continue;
            }
            let status = self.var_status[j];
            let dj = self.reduced_costs[j];
            match status {
                VarStatus::AtLower => {
                    if alpha_eff > PIVOT_TOL {
                        let ratio = dj.max(0.0) / alpha_eff;
                        let harris_ratio = (dj.max(0.0) + d_tol) / alpha_eff;
                        self.candidates.push(RatioCandidate {
                            var: j,
                            abs_alpha: alpha_eff,
                            ratio,
                            harris_ratio,
                            is_free: false,
                        });
                    }
                }
                VarStatus::AtUpper => {
                    if alpha_eff < -PIVOT_TOL {
                        let abs_a = -alpha_eff;
                        let ratio = (-dj).max(0.0) / abs_a;
                        let harris_ratio = ((-dj).max(0.0) + d_tol) / abs_a;
                        self.candidates.push(RatioCandidate {
                            var: j,
                            abs_alpha: abs_a,
                            ratio,
                            harris_ratio,
                            is_free: false,
                        });
                    }
                }
                VarStatus::Zero => {
                    // Free nonbasic variable: can move in either direction at ratio 0!
                    self.candidates.push(RatioCandidate {
                        var: j,
                        abs_alpha: alpha_eff.abs(),
                        ratio: 0.0,
                        harris_ratio: 0.0,
                        is_free: true,
                    });
                }
                VarStatus::Basic(_) | VarStatus::Fixed => {}
            }
        }

        if self.candidates.is_empty() {
            return None;
        }

        // If any free variable is eligible, immediately pick the one with largest |alpha|.
        if let Some(best_free) = self
            .candidates
            .iter()
            .filter(|c| c.is_free)
            .max_by(|a, b| a.abs_alpha.total_cmp(&b.abs_alpha))
        {
            let q = best_free.var;
            return Some((q, self.row_alpha_vals[q], Vec::new()));
        }

        // Sort candidates by exact ratio (tie-break deterministically by largest |alpha|, then var).
        self.candidates.sort_by(|a, b| {
            a.ratio
                .total_cmp(&b.ratio)
                .then_with(|| b.abs_alpha.total_cmp(&a.abs_alpha))
                .then_with(|| a.var.cmp(&b.var))
        });

        // BFRT scan: flip double-bounded variables while violation remains positive.
        let mut rem_viol = violation;
        let mut stop_idx = 0usize;
        let mut tentative_flips = Vec::new();

        while stop_idx < self.candidates.len() {
            let cand = self.candidates[stop_idx];
            let j = cand.var;
            let l = self.lb[j];
            let u = self.ub[j];
            if l.is_finite() && u.is_finite() {
                let span = u - l;
                let step_reduction = cand.abs_alpha * span;
                if rem_viol > step_reduction + self.config.primal_tol
                    && stop_idx + 1 < self.candidates.len()
                {
                    tentative_flips.push((j, cand.ratio));
                    rem_viol -= step_reduction;
                    stop_idx += 1;
                    continue;
                }
            }
            break;
        }

        // Harris Pass 1 on remaining unflipped candidates [stop_idx..]:
        let mut theta_max = f64::INFINITY;
        for cand in &self.candidates[stop_idx..] {
            if cand.harris_ratio < theta_max {
                theta_max = cand.harris_ratio;
            }
        }

        // Harris Pass 2: pick numerically largest |alpha| among candidates with exact ratio <= theta_max.
        let mut best_cand = self.candidates[stop_idx];
        for cand in &self.candidates[stop_idx..] {
            if cand.ratio <= theta_max + 1e-15 {
                if cand.abs_alpha > best_cand.abs_alpha * (1.0 + 1e-12)
                    || ((cand.abs_alpha - best_cand.abs_alpha).abs() <= 1e-12 * best_cand.abs_alpha
                        && cand.ratio < best_cand.ratio)
                {
                    best_cand = *cand;
                }
            } else {
                break;
            }
        }

        // Commit only flips whose exact ratio <= best_cand.ratio (preserves dual feasibility).
        let flips: Vec<usize> = tentative_flips
            .into_iter()
            .filter(|&(_, r)| r <= best_cand.ratio + 1e-15)
            .map(|(j, _)| j)
            .collect();

        let q = best_cand.var;
        Some((q, self.row_alpha_vals[q], flips))
    }

    fn apply_bound_flips(&mut self, flips: &[usize]) {
        self.flip_rhs.fill(0.0);
        let mut any_nz = false;
        let n = self.num_cols;

        for &j in flips {
            let delta = match self.var_status[j] {
                VarStatus::AtLower => {
                    self.var_status[j] = VarStatus::AtUpper;
                    self.ub[j] - self.lb[j]
                }
                VarStatus::AtUpper => {
                    self.var_status[j] = VarStatus::AtLower;
                    self.lb[j] - self.ub[j]
                }
                _ => continue,
            };
            if delta == 0.0 {
                continue;
            }
            any_nz = true;
            if j < n {
                for pos in self.col_starts[j]..self.col_starts[j + 1] {
                    self.flip_rhs[self.col_rows[pos]] += self.col_vals[pos] * delta;
                }
            } else {
                self.flip_rhs[j - n] -= delta;
            }
        }

        if any_nz {
            self.factor.ftran_dense(&mut self.flip_rhs);
            for i in 0..self.num_rows {
                self.x_basic[i] -= self.flip_rhs[i];
            }
        }
    }

    fn ftran_var_col(&mut self, var: usize) {
        let n = self.num_cols;
        if var < n {
            let start = self.col_starts[var];
            let end = self.col_starts[var + 1];
            let mut col_entries = Vec::with_capacity(end - start);
            for pos in start..end {
                col_entries.push((self.col_rows[pos], self.col_vals[pos]));
            }
            self.factor.ftran_sparse(&col_entries, &mut self.alpha_q);
        } else {
            let r = var - n;
            let col_entries = [(r, -1.0)];
            self.factor.ftran_sparse(&col_entries, &mut self.alpha_q);
        }
    }

    fn refactorize_and_recompute(&mut self, reset_dse_if_singular: bool) {
        let m = self.num_rows;
        let n = self.num_cols;

        loop {
            let basic_vars = &self.basic_vars;
            let col_starts = &self.col_starts;
            let col_rows = &self.col_rows;
            let col_vals = &self.col_vals;

            let res = self.factor.factorize(m, |pos, out| {
                let v = basic_vars[pos];
                if v < n {
                    for idx in col_starts[v]..col_starts[v + 1] {
                        out.push((col_rows[idx], col_vals[idx]));
                    }
                } else {
                    out.push((v - n, -1.0));
                }
            });

            if res.singular_cols.is_empty() {
                break;
            }

            // Repair singular basis positions by inserting the unmatched logical variables.
            for (&s_pos, &s_row) in res.singular_cols.iter().zip(res.singular_rows.iter()) {
                let old_v = self.basic_vars[s_pos];
                self.var_status[old_v] =
                    default_nonbasic_status(self.lb[old_v], self.ub[old_v], self.cost[old_v]);

                let logical = n + s_row;
                // If that logical was somehow already basic elsewhere, swap cleanly.
                if let VarStatus::Basic(other_pos) = self.var_status[logical] {
                    self.basic_vars[other_pos] = old_v;
                    self.var_status[old_v] = VarStatus::Basic(other_pos);
                }
                self.basic_vars[s_pos] = logical;
                self.var_status[logical] = VarStatus::Basic(s_pos);
                if reset_dse_if_singular {
                    self.dse_weights[s_pos] = 1.0;
                }
            }
        }

        self.recompute_duals();
        self.recompute_primal();
    }

    fn recompute_duals(&mut self) {
        let m = self.num_rows;
        let n = self.num_cols;

        for p in 0..m {
            self.dual_y[p] = self.cost[self.basic_vars[p]];
        }
        self.factor.btran_dense(&mut self.dual_y);

        // Compute reduced costs for all structural and logical variables.
        for j in 0..n {
            if matches!(self.var_status[j], VarStatus::Basic(_)) {
                self.reduced_costs[j] = 0.0;
            } else {
                let mut dot = 0.0_f64;
                for pos in self.col_starts[j]..self.col_starts[j + 1] {
                    dot += self.col_vals[pos] * self.dual_y[self.col_rows[pos]];
                }
                self.reduced_costs[j] = self.cost[j] - dot;
            }
        }
        for r in 0..m {
            let v = n + r;
            if matches!(self.var_status[v], VarStatus::Basic(_)) {
                self.reduced_costs[v] = 0.0;
            } else {
                self.reduced_costs[v] = self.cost[v] + self.dual_y[r];
            }
        }
    }

    fn recompute_primal(&mut self) {
        let m = self.num_rows;
        let n = self.num_cols;
        self.x_basic.fill(0.0);

        for j in 0..n {
            if matches!(self.var_status[j], VarStatus::Basic(_)) {
                continue;
            }
            let xj = self.nonbasic_val(j);
            if xj == 0.0 {
                continue;
            }
            for pos in self.col_starts[j]..self.col_starts[j + 1] {
                self.x_basic[self.col_rows[pos]] -= self.col_vals[pos] * xj;
            }
        }
        for r in 0..m {
            let v = n + r;
            if matches!(self.var_status[v], VarStatus::Basic(_)) {
                continue;
            }
            let xv = self.nonbasic_val(v);
            if xv != 0.0 {
                self.x_basic[r] += xv;
            }
        }

        self.factor.ftran_dense(&mut self.x_basic);
    }

    fn align_nonbasic_statuses(&mut self) {
        for v in 0..self.total_vars {
            if matches!(self.var_status[v], VarStatus::Basic(_)) {
                continue;
            }
            self.var_status[v] =
                default_nonbasic_status(self.lb[v], self.ub[v], self.reduced_costs[v]);
        }
    }

    fn max_dual_infeas(&self) -> f64 {
        let mut max_inf = 0.0_f64;
        for v in 0..self.total_vars {
            let d = self.reduced_costs[v];
            let inf = match self.var_status[v] {
                VarStatus::AtLower => (-d).max(0.0),
                VarStatus::AtUpper => d.max(0.0),
                VarStatus::Zero => d.abs(),
                VarStatus::Basic(_) | VarStatus::Fixed => 0.0,
            };
            max_inf = max_inf.max(inf);
        }
        max_inf
    }

    fn dual_tol(&self) -> f64 {
        self.config.dual_tol * (1.0 + 1e-3 * self.max_abs_cost).min(1e3)
    }

    fn nonbasic_val(&self, v: usize) -> f64 {
        match self.var_status[v] {
            VarStatus::AtLower | VarStatus::Fixed => self.lb[v],
            VarStatus::AtUpper => self.ub[v],
            VarStatus::Zero | VarStatus::Basic(_) => 0.0,
        }
    }

    fn current_min_obj(&self) -> f64 {
        let mut obj = self.orig_lp.min_obj_offset;
        for p in 0..self.num_rows {
            let v = self.basic_vars[p];
            if self.cost[v] != 0.0 {
                obj += self.cost[v] * self.x_basic[p];
            }
        }
        for v in 0..self.total_vars {
            if !matches!(self.var_status[v], VarStatus::Basic(_)) && self.cost[v] != 0.0 {
                obj += self.cost[v] * self.nonbasic_val(v);
            }
        }
        obj
    }

    fn apply_cost_perturbation(&mut self) {
        let base_mag = (1e-5 * self.max_abs_cost).clamp(1e-5, 1e-3);
        for v in 0..self.total_vars {
            let shift = match self.var_status[v] {
                VarStatus::AtLower => {
                    let u = self.next_rand_unit();
                    base_mag * (0.25 + u)
                }
                VarStatus::AtUpper => {
                    let u = self.next_rand_unit();
                    -base_mag * (0.25 + u)
                }
                VarStatus::Basic(_) | VarStatus::Fixed | VarStatus::Zero => 0.0,
            };
            if shift != 0.0 {
                self.cost[v] += shift;
                self.reduced_costs[v] += shift;
            }
        }
    }

    fn next_rand_unit(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    fn build_solution(&self, status: LpStatus) -> LpSolution {
        let n = self.num_cols;
        let m = self.num_rows;

        // Unscale structural primal variables.
        let mut primal = vec![0.0_f64; n];
        for j in 0..n {
            let scaled_x = match self.var_status[j] {
                VarStatus::Basic(p) => self.x_basic[p],
                _ => self.nonbasic_val(j),
            };
            let mut x = scaled_x * self.scaling.col_scale[j];
            // Clamp tiny numerical noise within original bounds.
            if x < self.orig_lp.col_lb[j] && self.orig_lp.col_lb[j] - x <= 1e-7 {
                x = self.orig_lp.col_lb[j];
            } else if x > self.orig_lp.col_ub[j] && x - self.orig_lp.col_ub[j] <= 1e-7 {
                x = self.orig_lp.col_ub[j];
            }
            primal[j] = x;
        }

        // Unscale dual multipliers: y_orig[i] = row_scale[i] * y_scaled[i].
        let mut row_duals = vec![0.0_f64; m];
        for i in 0..m {
            row_duals[i] = self.dual_y[i] * self.scaling.row_scale[i];
        }

        // Recompute exact unscaled reduced costs on the original LP for safe dual bounding.
        let mut reduced_costs = vec![0.0_f64; n];
        for j in 0..n {
            let mut dot = 0.0_f64;
            for pos in self.orig_lp.col_starts[j]..self.orig_lp.col_starts[j + 1] {
                dot += self.orig_lp.col_vals[pos] * row_duals[self.orig_lp.col_rows[pos]];
            }
            reduced_costs[j] = self.orig_lp.obj[j] - dot;
        }

        let min_primal_obj = if status == LpStatus::Optimal {
            let mut s = self.orig_lp.min_obj_offset;
            for j in 0..n {
                s += self.orig_lp.obj[j] * primal[j];
            }
            s
        } else if status == LpStatus::Infeasible {
            f64::INFINITY
        } else if status == LpStatus::Unbounded {
            f64::NEG_INFINITY
        } else {
            self.current_min_obj()
        };

        let safe_dual_bound = if matches!(
            status,
            LpStatus::Optimal | LpStatus::IterationLimit | LpStatus::TimeLimit
        ) {
            compute_safe_dual_bound(self.orig_lp, &row_duals, &reduced_costs)
                .map(|min_db| self.orig_lp.to_orig_obj(min_db))
        } else {
            None
        };

        let basis = Basis {
            basic_vars: self.basic_vars.clone(),
            var_status: self.var_status.clone(),
            dse_weights: Some(self.dse_weights.clone()),
        };

        LpSolution {
            status,
            obj_value: self.orig_lp.to_orig_obj(min_primal_obj),
            safe_dual_bound,
            primal,
            row_duals,
            reduced_costs,
            basis,
            iters: self.iters,
        }
    }
}

/// Computes a Neumaier-Shcherbina safe dual lower bound (in minimization canonical form)
/// directly on the original unscaled LP using `row_duals` and `reduced_costs`.
///
/// For any feasible `(x, s)` satisfying `A x - s = 0`, `l <= x <= u`, `L <= s <= U`:
/// `c^T x = sum_j d_j x_j + sum_i y_i s_i >= sum_j bound_min(d_j, l_j, u_j) + sum_i bound_min(y_i, L_i, U_i)`.
fn compute_safe_dual_bound(
    lp: &LpProblem,
    row_duals: &[f64],
    reduced_costs: &[f64],
) -> Option<f64> {
    let mut bound = lp.min_obj_offset;

    for j in 0..lp.num_cols {
        let d = reduced_costs[j];
        let tol = 1e-7 * (1.0 + lp.obj[j].abs());
        if d > ZERO_TOL {
            if lp.col_lb[j].is_finite() {
                bound += d * lp.col_lb[j];
            } else if d > tol {
                return None;
            }
        } else if d < -ZERO_TOL {
            if lp.col_ub[j].is_finite() {
                bound += d * lp.col_ub[j];
            } else if -d > tol {
                return None;
            }
        }
    }

    for i in 0..lp.num_rows {
        let y = row_duals[i];
        let tol = 1e-7 * (1.0 + y.abs());
        if y > ZERO_TOL {
            if lp.row_lhs[i].is_finite() {
                bound += y * lp.row_lhs[i];
            } else if y > tol {
                return None;
            }
        } else if y < -ZERO_TOL {
            if lp.row_rhs[i].is_finite() {
                bound += y * lp.row_rhs[i];
            } else if -y > tol {
                return None;
            }
        }
    }

    if bound.is_finite() { Some(bound) } else { None }
}

fn scale_bound(b: f64, factor: f64) -> f64 {
    if b.is_finite() { b * factor } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::{solve_lp, solve_lp_with_basis};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn solves_bounded_and_ranged_lp_to_exact_optimum() {
        // min -5 x0 - 4 x1
        // s.t. 6 x0 + 4 x1 <= 24
        //      1 x0 + 2 x1 <= 6
        //      -1 x0 + 1 x1 <= 1
        //      0 <= x0 <= 10, 0 <= x1 <= 2
        // Optimal: x0 = 3, x1 = 1.5, obj = -21.0
        let prob = MipProblem::new(
            "tiny_lp".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 2.0,
                    obj: -4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 24.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![6.0, 4.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 6.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 2.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1.0, 1.0],
                },
            ],
        );

        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj_value - (-21.0)).abs() < 1e-9);
        assert!((sol.primal[0] - 3.0).abs() < 1e-9);
        assert!((sol.primal[1] - 1.5).abs() < 1e-9);
        assert!((sol.safe_dual_bound.unwrap_or(0.0) - (-21.0)).abs() < 1e-7);

        // Warm-start child branch: x1 <= 1.0 -> optimal x0 = 10/3, x1 = 1, obj = -62/3
        let mut child_lp = lp.clone();
        child_lp.col_ub[1] = 1.0;
        let child_sol = solve_lp_with_basis(&child_lp, &sol.basis, &LpConfig::default());
        assert_eq!(child_sol.status, LpStatus::Optimal);
        assert!((child_sol.obj_value - (-62.0 / 3.0)).abs() < 1e-8);
        assert!(child_sol.iters <= 3);
    }

    #[test]
    fn handles_free_vars_equality_rows_infeasible_and_unbounded() {
        // Free variable x0, equality x0 + x1 = 5, x1 >= 0, min 2 x0 + 5 x1 -> unbounded!
        let unbd = MipProblem::new(
            "unbd".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: f64::NEG_INFINITY,
                    ub: f64::INFINITY,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 5.0,
                },
            ],
            vec![ConstraintRow {
                name: "eq".to_string(),
                sense: RowSense::Eq,
                lhs: 5.0,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        // Wait: x0 = 5 - x1, obj = 2(5 - x1) + 5 x1 = 10 + 3 x1 >= 10 (bounded at x1=0, x0=5!).
        let lp_bounded = LpProblem::from_mip(&unbd, None, None);
        let sol_b = solve_lp(&lp_bounded, &LpConfig::default());
        assert_eq!(sol_b.status, LpStatus::Optimal);
        assert!((sol_b.obj_value - 10.0).abs() < 1e-9);
        assert!((sol_b.primal[0] - 5.0).abs() < 1e-9);
        assert!((sol_b.primal[1] - 0.0).abs() < 1e-9);

        // Now flip obj of x1 to 1.0: obj = 10 - x1 -> truly unbounded!
        let mut lp_unbd = lp_bounded.clone();
        lp_unbd.obj[1] = 1.0;
        let sol_u = solve_lp(&lp_unbd, &LpConfig::default());
        assert_eq!(sol_u.status, LpStatus::Unbounded);

        // Infeasible LP: x0 + x1 = 5, x0 + x1 <= 4.
        let mut lp_inf = lp_bounded;
        lp_inf.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 4.0);
        let sol_i = solve_lp(&lp_inf, &LpConfig::default());
        assert_eq!(sol_i.status, LpStatus::Infeasible);
    }

    #[test]
    fn warm_starts_after_appending_cut_row() {
        // min -x0 - x1 s.t. x0 + x1 <= 2.5, x0 <= 1.5, x1 <= 1.5, x >= 0 -> obj = -2.5
        let prob = MipProblem::new(
            "cut_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.5,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.5,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.5,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol1 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - (-2.5)).abs() < 1e-9);

        // Append cut x0 + x1 <= 2.0 and warm-start!
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 2.0);
        let mut basis = sol1.basis;
        basis.extend_for_new_rows(lp.num_cols, 1);
        let sol2 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol2.status, LpStatus::Optimal);
        assert!((sol2.obj_value - (-2.0)).abs() < 1e-9);
        assert!(sol2.iters <= 2);
    }
}
