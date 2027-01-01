//! Column sifting (working-set simplex) with elastic slacks, Devex primal reoptimization,
//! and sparse/dense excluded-column dual & Farkas pricing.

mod primal_devex;

use crate::lp::dual_simplex::{DualSimplexSolver, PIVOT_TOL, PhaseResult, RefactorCause};
use crate::lp::simplex_phase::{PerturbPolicy, SolveContext};
use crate::lp::{VarStatus, VarStatusKind};

pub(in crate::lp) use self::primal_devex::PrimalDevexOutcome;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SiftingPolicy {
    #[default]
    Auto,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lp) enum ColdStartBasisPolicy {
    AllLogical,
    TriangularCrash,
}

const MAX_SIFT_PASSES: usize = 24;
const SIFT_MIN_ROWS: usize = 16;
const SIFT_MIN_COLS: usize = 2_048;
const SIFT_MIN_ASPECT: usize = 5;
pub(super) const FIXED_BOUND_TOL: f64 = 1e-12;
pub(super) const DEVEX_MIN_WEIGHT: f64 = 1.0;
pub(super) const DEVEX_MAX_WEIGHT: f64 = 1e12;
const DEVEX_DRIFT_RATIO: f64 = 4.0;
const DEVEX_BAD_RESET_LIMIT: u32 = 16;

#[derive(Debug, Default)]
pub(super) struct DevexState {
    pub(super) in_ref: Vec<bool>,
    pub(super) weights: Vec<f64>,
    pub(super) pivots_since_reset: u32,
    bad_weight_count: u32,
    initialized_len: usize,
}

impl DevexState {
    pub(super) fn invalidate(&mut self) {
        self.initialized_len = 0;
        self.pivots_since_reset = 0;
        self.bad_weight_count = 0;
    }

    pub(super) fn ensure_initialized(
        &mut self,
        total: usize,
        var_status: &[VarStatus],
        work_cols: Option<&[usize]>,
        n_cols: usize,
    ) {
        if self.initialized_len != total || self.in_ref.len() != total {
            self.reset(total, var_status, work_cols, n_cols);
        }
    }

    pub(super) fn reset(
        &mut self,
        total: usize,
        var_status: &[VarStatus],
        work_cols: Option<&[usize]>,
        n_cols: usize,
    ) {
        if self.in_ref.len() != total {
            self.in_ref.resize(total, false);
            self.weights.resize(total, DEVEX_MIN_WEIGHT);
        }
        let mut init_var = |v: usize| {
            self.in_ref[v] = !var_status[v].is_basic();
            self.weights[v] = DEVEX_MIN_WEIGHT;
        };
        if let Some(cols) = work_cols {
            for &v in cols {
                init_var(v);
            }
            for v in n_cols..total {
                init_var(v);
            }
        } else {
            for v in 0..total {
                init_var(v);
            }
        }
        self.pivots_since_reset = 0;
        self.bad_weight_count = 0;
        self.initialized_len = total;
    }

    fn register_added_cols(&mut self, cols: &[usize], total: usize) {
        if self.initialized_len != total || self.in_ref.len() != total {
            return;
        }
        for &j in cols {
            self.in_ref[j] = true;
            self.weights[j] = DEVEX_MIN_WEIGHT;
        }
    }

    #[inline]
    pub(super) fn exact_col_weight(
        &self,
        q: usize,
        basic_vars: &[usize],
        idx: &[usize],
        vals: &[f64],
    ) -> f64 {
        let mut norm_sq = if self.in_ref[q] { 1.0 } else { 0.0 };
        for (&i, &a_i) in idx.iter().zip(vals.iter()) {
            if self.in_ref[basic_vars[i]] {
                norm_sq += a_i * a_i;
            }
        }
        norm_sq.max(DEVEX_MIN_WEIGHT)
    }

    #[inline]
    pub(super) fn record_drift(&mut self, q: usize, exact_w: f64) {
        let est = self.weights[q];
        if exact_w > DEVEX_DRIFT_RATIO * est || est > DEVEX_DRIFT_RATIO * exact_w {
            self.bad_weight_count = self.bad_weight_count.saturating_add(1);
        }
        self.weights[q] = exact_w.clamp(DEVEX_MIN_WEIGHT, DEVEX_MAX_WEIGHT);
    }

    #[inline]
    pub(super) fn needs_reset(&self, m: usize) -> bool {
        self.bad_weight_count >= DEVEX_BAD_RESET_LIMIT
            || self.pivots_since_reset >= (m.clamp(128, 512)) as u32
    }
}

#[derive(Debug, Clone, Copy)]
struct ElasticEntry {
    var: usize,
    orig_lb: f64,
    orig_ub: f64,
    orig_cost: f64,
}

#[derive(Debug, Default)]
struct ElasticSlacks {
    entries: Vec<ElasticEntry>,
    orig_max_abs_cost: f64,
}

impl ElasticSlacks {
    #[inline]
    fn is_active(&self) -> bool {
        !self.entries.is_empty()
    }

    fn all_orig_feasible(&self, solver: &DualSimplexSolver) -> bool {
        let p_tol = solver.meta.config.primal_tol;
        self.entries.iter().all(|e| {
            let val = solver.basis.var_status[e.var]
                .basic_pos()
                .map_or_else(|| solver.nonbasic_val(e.var), |p| solver.basis.x_basic[p]);
            val >= e.orig_lb - p_tol && val <= e.orig_ub + p_tol
        })
    }

    fn restore(&mut self, solver: &mut DualSimplexSolver) {
        if self.entries.is_empty() {
            return;
        }
        for e in self.entries.drain(..) {
            solver.bc.lb[e.var] = e.orig_lb;
            solver.bc.ub[e.var] = e.orig_ub;
            solver.bc.cost[e.var] = e.orig_cost;
            if !solver.basis.var_status[e.var].is_basic()
                && (e.orig_ub - e.orig_lb).abs() <= FIXED_BOUND_TOL
            {
                solver.set_var_status(e.var, VarStatus::FIXED);
            }
        }
        solver.bc.max_abs_cost = self.orig_max_abs_cost;
        solver.sync_basic_bounds();
    }
}

#[derive(Debug, Default)]
struct WorkCsr {
    starts: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f64>,
}

#[derive(Debug, Default)]
pub(in crate::lp) struct SiftState {
    pub(in crate::lp) active: bool,
    pub(in crate::lp) work_cols: Vec<usize>,
    in_work: Vec<bool>,
    csr: WorkCsr,
    alpha_work: Vec<f64>,
    pub(in crate::lp) excluded_rhs: Vec<f64>,
    pub(in crate::lp) excluded_obj: f64,
    pub(in crate::lp) last_infeas_sign: f64,
    full_dot: Vec<f64>,
    score_buf: Vec<(usize, f64)>,
    pub(super) devex: DevexState,
}

impl Clone for SiftState {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl SiftState {
    #[inline]
    pub(in crate::lp) fn clear_active(&mut self) {
        self.active = false;
    }

    pub(in crate::lp) fn invalidate_all(&mut self) {
        self.active = false;
        self.work_cols.clear();
        self.in_work.clear();
        self.csr.starts.clear();
        self.csr.cols.clear();
        self.csr.vals.clear();
        self.devex.invalidate();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrimalReopt {
    Skip,
    Ready,
}

enum PassAction {
    Continue(PrimalReopt),
    Done(PhaseResult),
    FallbackFull,
}

enum ExcludedDualPricing {
    CertifiedAndSynced,
    Violators(Vec<(usize, f64, f64)>),
}

impl DualSimplexSolver {
    #[inline]
    pub(in crate::lp) fn should_use_sifting(&self, obj_override: Option<&[f64]>) -> bool {
        if self.meta.config.sifting == SiftingPolicy::Disabled || obj_override.is_some() {
            return false;
        }
        let (m, n) = (self.model.num_rows(), self.model.num_cols());
        m >= SIFT_MIN_ROWS && n >= SIFT_MIN_COLS && n >= m.saturating_mul(SIFT_MIN_ASPECT)
    }

    pub(in crate::lp) fn cold_start_basis_policy(
        &self,
        obj_override: Option<&[f64]>,
    ) -> ColdStartBasisPolicy {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        let has_nz_bounded = (0..m).any(|r| {
            let (l, u) = (self.bc.lb[n + r], self.bc.ub[n + r]);
            l.is_finite() && u.is_finite() && (l > 1e-9 || u < -1e-9)
        });
        if self.should_use_sifting(obj_override) && has_nz_bounded {
            ColdStartBasisPolicy::AllLogical
        } else {
            ColdStartBasisPolicy::TriangularCrash
        }
    }

    fn sift_try_activate_elastic(&mut self) -> ElasticSlacks {
        let mut elastic = ElasticSlacks::default();
        self.recompute_primal();
        let (m, n, p_tol) = (
            self.model.num_rows(),
            self.model.num_cols(),
            self.meta.config.primal_tol,
        );
        let penalty_m = (1e3 * self.bc.max_abs_cost).clamp(1e3, 1e6);

        for r in 0..m {
            let v = n + r;
            let (orig_lb, orig_ub) = (self.bc.lb[v], self.bc.ub[v]);
            let Some(p) = (orig_lb.is_finite() && orig_ub.is_finite())
                .then(|| self.basis.var_status[v].basic_pos())
                .flatten()
            else {
                continue;
            };
            let s_r = self.basis.x_basic[p];
            if s_r < orig_lb - p_tol || s_r > orig_ub + p_tol {
                elastic.entries.push(ElasticEntry {
                    var: v,
                    orig_lb,
                    orig_ub,
                    orig_cost: self.bc.cost[v],
                });
                if s_r < orig_lb - p_tol {
                    self.bc.lb[v] = s_r.min(0.0) - 10.0 * (1.0 + orig_lb.abs());
                    self.bc.cost[v] = -penalty_m;
                } else {
                    self.bc.ub[v] = s_r.max(0.0) + 10.0 * (1.0 + orig_ub.abs());
                    self.bc.cost[v] = penalty_m;
                }
            }
        }
        if elastic.entries.is_empty() {
            return elastic;
        }
        elastic.orig_max_abs_cost = self.bc.max_abs_cost;
        self.sync_basic_bounds();
        self.rebuild_infeas_rows();
        if self.select_leaving_row(false).is_some() {
            elastic.restore(self);
            self.rebuild_infeas_rows();
            return elastic;
        }
        self.bc.max_abs_cost = self.bc.max_abs_cost.max(penalty_m);
        self.recompute_duals();
        elastic
    }

    fn sift_solve_restricted_pass(
        &mut self,
        primal_reopt: PrimalReopt,
        cur_has_pos: &mut bool,
        eff_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
        solve_ctx: SolveContext,
    ) -> PhaseResult {
        if primal_reopt == PrimalReopt::Ready {
            let max_primal = (self.model.num_rows().saturating_mul(16) as u64).clamp(8_192, 65_536);
            match self.run_primal_devex_phase_ii(max_primal, true) {
                PrimalDevexOutcome::Optimal => return PhaseResult::Optimal,
                PrimalDevexOutcome::IterationLimit => return PhaseResult::IterationLimit,
                PrimalDevexOutcome::TimeLimit => return PhaseResult::TimeLimit,
                PrimalDevexOutcome::NeedDualCleanup => {
                    return self.run_dual_phase_ii(
                        PerturbPolicy::Allowed,
                        eff_cutoff,
                        obj_override,
                        solve_ctx,
                    );
                }
                PrimalDevexOutcome::Fallback => {
                    self.repair_dual_infeas_nonbasic();
                    *cur_has_pos = true;
                }
            }
        }
        if self.max_dual_infeas() > self.dual_tol() {
            let p1 = self.run_dual_phase_i(*cur_has_pos);
            *cur_has_pos = true;
            if p1 != PhaseResult::Optimal {
                return p1;
            }
        }
        self.recompute_primal();
        *cur_has_pos = true;
        self.run_dual_phase_ii(PerturbPolicy::Allowed, eff_cutoff, obj_override, solve_ctx)
    }

    fn sift_handle_infeasible_pass(
        &mut self,
        pass: usize,
        add_cap: usize,
        elastic: &mut ElasticSlacks,
    ) -> PassAction {
        if self.meta.last_farkas_ray.is_some() {
            elastic.restore(self);
            self.sift.clear_active();
            return PassAction::Done(PhaseResult::Infeasible);
        }
        let n = self.model.num_cols();
        let mut breakers = self.sift_price_excluded_farkas(self.sift.last_infeas_sign);
        if breakers.is_empty()
            || pass + 1 >= MAX_SIFT_PASSES
            || self.sift.work_cols.len() + breakers.len().min(add_cap) >= (n * 2) / 3
        {
            return PassAction::FallbackFull;
        }
        if breakers.len() > add_cap {
            breakers.select_nth_unstable_by(add_cap, |a, b| {
                a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0))
            });
            breakers.truncate(add_cap);
        }
        self.sift_add_columns(&breakers, true);
        PassAction::Continue(PrimalReopt::Skip)
    }

    fn sift_handle_optimal_pass(
        &mut self,
        pass: usize,
        add_cap: usize,
        elastic: &mut ElasticSlacks,
    ) -> PassAction {
        if elastic.is_active() && elastic.all_orig_feasible(self) {
            elastic.restore(self);
            self.recompute_duals();
            self.sift.devex.invalidate();
            return PassAction::Continue(PrimalReopt::Ready);
        }
        let n = self.model.num_cols();
        let mut violators = match self.sift_price_excluded_duals() {
            ExcludedDualPricing::CertifiedAndSynced => {
                if elastic.is_active() {
                    return PassAction::FallbackFull;
                }
                self.sift.clear_active();
                return PassAction::Done(PhaseResult::Optimal);
            }
            ExcludedDualPricing::Violators(v) => v,
        };
        if pass + 1 >= MAX_SIFT_PASSES
            || self.sift.work_cols.len() + violators.len().min(add_cap) >= (n * 2) / 3
        {
            return PassAction::FallbackFull;
        }
        if violators.len() > add_cap {
            violators.select_nth_unstable_by(add_cap, |a, b| {
                b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0))
            });
            violators.truncate(add_cap);
        }
        self.sift_add_columns(&violators, false);
        PassAction::Continue(PrimalReopt::Ready)
    }

    pub(in crate::lp) fn solve_sifted_phases(
        &mut self,
        has_positions: bool,
        solve_ctx: SolveContext,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
    ) -> PhaseResult {
        let base_add_cap = (self.model.num_rows() / 2).clamp(512, 2_048);
        self.sift_init_or_refresh(has_positions);
        let mut elastic = if has_positions {
            ElasticSlacks::default()
        } else {
            self.sift_try_activate_elastic()
        };
        let mut cur_has_pos = has_positions;
        let mut primal_reopt = if elastic.is_active() {
            PrimalReopt::Ready
        } else {
            PrimalReopt::Skip
        };

        for pass in 0..MAX_SIFT_PASSES {
            let add_cap = if pass >= 4 {
                base_add_cap.saturating_mul(2).min(4_096)
            } else {
                base_add_cap
            };
            let eff_cutoff = (!elastic.is_active()).then_some(dual_cutoff).flatten();
            let p2 = self.sift_solve_restricted_pass(
                primal_reopt,
                &mut cur_has_pos,
                eff_cutoff,
                obj_override,
                solve_ctx,
            );
            let action = match p2 {
                PhaseResult::DualCutoff => {
                    elastic.restore(self);
                    self.sift.clear_active();
                    PassAction::Done(PhaseResult::DualCutoff)
                }
                PhaseResult::TimeLimit | PhaseResult::IterationLimit => {
                    let was_elastic = elastic.is_active();
                    elastic.restore(self);
                    self.sift.clear_active();
                    if was_elastic {
                        self.recompute_duals();
                    }
                    PassAction::Done(p2)
                }
                PhaseResult::NumericalError => PassAction::FallbackFull,
                PhaseResult::Infeasible => {
                    self.sift_handle_infeasible_pass(pass, add_cap, &mut elastic)
                }
                PhaseResult::Optimal => self.sift_handle_optimal_pass(pass, add_cap, &mut elastic),
            };
            match action {
                PassAction::Continue(next_reopt) => primal_reopt = next_reopt,
                PassAction::Done(res) => return res,
                PassAction::FallbackFull => break,
            }
        }
        elastic.restore(self);
        self.sift_fallback_full(true, solve_ctx, dual_cutoff, obj_override)
    }

    fn sift_fallback_full(
        &mut self,
        has_positions: bool,
        solve_ctx: SolveContext,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
    ) -> PhaseResult {
        self.sift.clear_active();
        if self.factor.num_etas() > 0 {
            self.refactorize_and_recompute(false, RefactorCause::BasisChange);
        } else {
            self.recompute_duals();
        }
        self.repair_dual_infeas_nonbasic();
        if self.max_dual_infeas() > self.dual_tol() {
            let p1 = self.run_dual_phase_i(has_positions);
            if p1 != PhaseResult::Optimal {
                return p1;
            }
        }
        self.recompute_primal();
        self.run_dual_phase_ii(PerturbPolicy::Allowed, dual_cutoff, obj_override, solve_ctx)
    }

    // -----------------------------------------------------------------------
    // Working set management, excluded-column pricing & sifted pivot row
    // -----------------------------------------------------------------------

    fn sift_init_or_refresh(&mut self, is_warm: bool) {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        let init_cap = m.saturating_mul(3).clamp(1_024, (n / 4).max(1_024));
        let max_cap = m.saturating_mul(10).clamp(4_096, (n / 2).max(4_096));

        if self.sift.work_cols.is_empty() || self.sift.in_work.len() != n {
            self.sift_build_initial_working_set(is_warm, init_cap);
        } else {
            let mut added_basic = false;
            for &v in &self.basis.basic_vars {
                if v < n && !self.sift.in_work[v] {
                    self.sift.in_work[v] = true;
                    self.sift.work_cols.push(v);
                    added_basic = true;
                }
            }
            if self.sift.work_cols.len() > max_cap {
                self.sift_prune_working_set(init_cap, &[]);
            } else if added_basic {
                self.sift.work_cols.sort_unstable();
                self.sift_rebuild_csr();
            }
        }
        self.sift_recompute_excluded_contrib();
        self.sift.devex.invalidate();
        self.sift.active = true;
    }

    fn sift_build_initial_working_set(&mut self, is_warm: bool, init_cap: usize) {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        self.sift.in_work.clear();
        self.sift.in_work.resize(n, false);
        self.sift.work_cols.clear();

        for &v in &self.basis.basic_vars {
            if v < n && !self.sift.in_work[v] {
                self.sift.in_work[v] = true;
                self.sift.work_cols.push(v);
            }
        }

        let (row_starts, row_cols) = (self.model.row_starts(), self.model.row_cols());
        for r in 0..m {
            let mut best = [(usize::MAX, f64::INFINITY); 3];
            for &c_u32 in &row_cols[row_starts[r]..row_starts[r + 1]] {
                let j = c_u32 as usize;
                if !self.basis.move_dir[j].is_active() {
                    continue;
                }
                let cand = (j, self.sift_init_col_score(j, is_warm));
                if cmp_score(cand, best[2]).is_lt() {
                    best[2] = cand;
                    if cmp_score(best[2], best[1]).is_lt() {
                        best.swap(1, 2);
                    }
                    if cmp_score(best[1], best[0]).is_lt() {
                        best.swap(0, 1);
                    }
                }
            }
            for (j, _) in best {
                if j != usize::MAX && !self.sift.in_work[j] {
                    self.sift.in_work[j] = true;
                    self.sift.work_cols.push(j);
                }
            }
        }

        if self.sift.work_cols.len() < init_cap {
            let need = init_cap - self.sift.work_cols.len();
            let mut score_buf = std::mem::take(&mut self.sift.score_buf);
            score_buf.clear();
            for j in 0..n {
                if !self.sift.in_work[j] && self.basis.move_dir[j].is_active() {
                    score_buf.push((j, self.sift_init_col_score(j, is_warm)));
                }
            }
            if score_buf.len() > need {
                score_buf.select_nth_unstable_by(need, |&a, &b| cmp_score(a, b));
                score_buf.truncate(need);
            }
            for &(j, _) in &score_buf {
                if !self.sift.in_work[j] {
                    self.sift.in_work[j] = true;
                    self.sift.work_cols.push(j);
                }
            }
            self.sift.score_buf = score_buf;
        }
        self.sift.work_cols.sort_unstable();
        self.sift_rebuild_csr();
    }

    #[inline]
    fn sift_init_col_score(&self, j: usize, is_warm: bool) -> f64 {
        let d = self.basis.reduced_costs[j];
        let raw = match self.basis.var_status[j].kind() {
            VarStatusKind::AtLower => d,
            VarStatusKind::AtUpper => -d,
            VarStatusKind::Zero => -d.abs(),
            VarStatusKind::Basic(_) | VarStatusKind::Fixed => return f64::INFINITY,
        };
        if !is_warm && raw > 0.0 {
            let cs = self.model.col_starts();
            raw / (cs[j + 1] - cs[j]).max(1) as f64
        } else {
            raw
        }
    }

    fn sift_rebuild_csr(&mut self) {
        let (m, wn) = (self.model.num_rows(), self.sift.work_cols.len());
        let (cs, cr, cv) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        self.sift.csr.starts.clear();
        self.sift.csr.starts.resize(m + 1, 0);
        let mut nnz = 0usize;
        for &j in &self.sift.work_cols {
            let (s, e) = (cs[j], cs[j + 1]);
            nnz += e - s;
            for &r in &cr[s..e] {
                self.sift.csr.starts[r + 1] += 1;
            }
        }
        for r in 0..m {
            self.sift.csr.starts[r + 1] += self.sift.csr.starts[r];
        }
        self.sift.csr.cols.resize(nnz, 0);
        self.sift.csr.vals.resize(nnz, 0.0);
        let mut cursor = self.sift.csr.starts[..m].to_vec();
        for (k, &j) in self.sift.work_cols.iter().enumerate() {
            for pos in cs[j]..cs[j + 1] {
                let dst = cursor[cr[pos]];
                self.sift.csr.cols[dst] = k as u32;
                self.sift.csr.vals[dst] = cv[pos];
                cursor[cr[pos]] += 1;
            }
        }
        if self.sift.alpha_work.len() < wn {
            self.sift.alpha_work.resize(wn, 0.0);
        }
    }

    fn sift_recompute_excluded_contrib(&mut self) {
        let (m, n) = (self.model.num_rows(), self.model.num_cols());
        let (cs, cr, cv) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        self.sift.excluded_rhs.resize(m, 0.0);
        self.sift.excluded_rhs.fill(0.0);
        let mut ex_obj = 0.0_f64;
        for j in 0..n {
            if self.sift.in_work[j] {
                continue;
            }
            debug_assert!(!self.basis.var_status[j].is_basic());
            let xj = self.nonbasic_val(j);
            if xj == 0.0 {
                continue;
            }
            if self.bc.cost[j] != 0.0 {
                ex_obj += self.bc.cost[j] * xj;
            }
            for pos in cs[j]..cs[j + 1] {
                self.sift.excluded_rhs[cr[pos]] -= cv[pos] * xj;
            }
        }
        self.sift.excluded_obj = ex_obj;
    }

    fn sift_prune_working_set(&mut self, target_cap: usize, protect: &[usize]) {
        if self.sift.work_cols.len() <= target_cap {
            return;
        }
        let mut score_buf = std::mem::take(&mut self.sift.score_buf);
        score_buf.clear();
        let mut keep = Vec::with_capacity(self.sift.work_cols.len());
        for &j in &self.sift.work_cols {
            if self.basis.var_status[j].is_basic() || protect.binary_search(&j).is_ok() {
                keep.push(j);
            } else {
                let d = self.basis.reduced_costs[j];
                let slack = match self.basis.var_status[j].kind() {
                    VarStatusKind::AtLower => d,
                    VarStatusKind::AtUpper => -d,
                    VarStatusKind::Zero => -d.abs(),
                    VarStatusKind::Fixed | VarStatusKind::Basic(_) => f64::INFINITY,
                };
                score_buf.push((j, slack));
            }
        }
        let rem = target_cap.saturating_sub(keep.len());
        if score_buf.len() > rem {
            score_buf.select_nth_unstable_by(rem, |&a, &b| cmp_score(a, b));
            for &(j, _) in &score_buf[rem..] {
                self.sift.in_work[j] = false;
            }
            keep.extend(score_buf[..rem].iter().map(|&(j, _)| j));
        } else {
            keep.extend(score_buf.iter().map(|&(j, _)| j));
        }
        keep.sort_unstable();
        self.sift.work_cols = keep;
        self.sift.score_buf = score_buf;
        self.sift_rebuild_csr();
    }

    fn sift_add_columns(&mut self, chosen: &[(usize, f64, f64)], flip_bounded: bool) {
        let (total, m, n) = (
            self.model.num_total(),
            self.model.num_rows(),
            self.model.num_cols(),
        );
        let max_cap = m.saturating_mul(10).clamp(4_096, (n / 2).max(4_096));
        let d_tol = self.dual_tol();
        let mut added = Vec::with_capacity(chosen.len());
        for &(j, dj, _) in chosen {
            self.basis.reduced_costs[j] = dj;
            if flip_bounded && (self.bc.ub[j] - self.bc.lb[j]).abs() > FIXED_BOUND_TOL {
                if self.basis.var_status[j] == VarStatus::AT_LOWER
                    && dj < -d_tol
                    && self.bc.ub[j].is_finite()
                {
                    self.set_var_status(j, VarStatus::AT_UPPER);
                } else if self.basis.var_status[j] == VarStatus::AT_UPPER
                    && dj > d_tol
                    && self.bc.lb[j].is_finite()
                {
                    self.set_var_status(j, VarStatus::AT_LOWER);
                }
            }
            if !self.sift.in_work[j] {
                self.sift.in_work[j] = true;
                self.sift.work_cols.push(j);
                added.push(j);
            }
        }
        self.sift.work_cols.sort_unstable();
        if self.sift.work_cols.len() > max_cap {
            added.sort_unstable();
            self.sift_prune_working_set((max_cap * 3) / 4, &added);
        } else {
            self.sift_rebuild_csr();
        }
        self.sift_recompute_excluded_contrib();
        self.sift.devex.register_added_cols(&added, total);
    }

    fn sift_price_excluded_duals(&mut self) -> ExcludedDualPricing {
        let (n, m, d_tol) = (
            self.model.num_cols(),
            self.model.num_rows(),
            self.dual_tol(),
        );
        let (rs, rc, rv) = (
            self.model.row_starts(),
            self.model.row_cols(),
            self.model.row_vals(),
        );
        let active_nnz: usize = (0..m)
            .filter(|&r| self.basis.dual_y[r] != 0.0)
            .map(|r| rs[r + 1] - rs[r])
            .sum();
        let total_nnz = self.model.nnz();
        let use_csr = active_nnz.saturating_mul(2) < total_nnz;

        self.sift.full_dot.resize(n, 0.0);
        if use_csr {
            self.sift.full_dot.fill(0.0);
            for (r, &yr) in self.basis.dual_y.iter().enumerate().take(m) {
                if yr != 0.0 {
                    for (&c_u32, &val) in rc[rs[r]..rs[r + 1]].iter().zip(&rv[rs[r]..rs[r + 1]]) {
                        self.sift.full_dot[c_u32 as usize] += yr * val;
                    }
                }
            }
        } else {
            let (cs, cr, cv) = (
                self.model.col_starts(),
                self.model.col_rows(),
                self.model.col_vals(),
            );
            for j in 0..n {
                if !self.sift.in_work[j] {
                    self.sift.full_dot[j] = (cs[j]..cs[j + 1])
                        .map(|p| cv[p] * self.basis.dual_y[cr[p]])
                        .sum();
                }
            }
        }

        let mut violators = Vec::new();
        for j in 0..n {
            if self.sift.in_work[j] {
                continue;
            }
            let dj = self.bc.cost[j] - self.sift.full_dot[j];
            let viol = match self.basis.var_status[j].kind() {
                VarStatusKind::AtLower => -dj,
                VarStatusKind::AtUpper => dj,
                VarStatusKind::Zero => dj.abs(),
                VarStatusKind::Fixed | VarStatusKind::Basic(_) => 0.0,
            };
            if viol > d_tol {
                violators.push((j, dj, viol));
            }
        }
        crate::work::add((n + if use_csr { active_nnz } else { total_nnz }) as u64);

        if violators.is_empty() {
            for j in 0..n {
                if !self.sift.in_work[j] {
                    self.basis.reduced_costs[j] = self.bc.cost[j] - self.sift.full_dot[j];
                }
            }
            ExcludedDualPricing::CertifiedAndSynced
        } else {
            ExcludedDualPricing::Violators(violators)
        }
    }

    fn sift_price_excluded_farkas(&mut self, leaving_sign: f64) -> Vec<(usize, f64, f64)> {
        let n = self.model.num_cols();
        let (rs, rc, rv) = (
            self.model.row_starts(),
            self.model.row_cols(),
            self.model.row_vals(),
        );
        self.sift.full_dot.resize(n, 0.0);
        self.sift.full_dot.fill(0.0);
        let mut work = 0usize;
        for (&r, &rho_r) in self.ftran.rho.indices.iter().zip(&self.ftran.rho.values) {
            work += rs[r + 1] - rs[r];
            for (&c_u32, &val) in rc[rs[r]..rs[r + 1]].iter().zip(&rv[rs[r]..rs[r + 1]]) {
                self.sift.full_dot[c_u32 as usize] += rho_r * val;
            }
        }
        crate::work::add((n + work) as u64);

        let (cs, cr, cv) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        let mut breakers = Vec::new();
        for j in 0..n {
            if self.sift.in_work[j] || !self.basis.move_dir[j].is_active() {
                continue;
            }
            let mv = self.basis.move_dir[j];
            let a = self.sift.full_dot[j];
            let aa = if mv.is_free() {
                a.abs()
            } else {
                (leaving_sign * f64::from(mv.code())) * a
            };
            if aa > PIVOT_TOL {
                let dot_y: f64 = (cs[j]..cs[j + 1])
                    .map(|p| cv[p] * self.basis.dual_y[cr[p]])
                    .sum();
                let dj = self.bc.cost[j] - dot_y;
                let dj_eff = if mv.is_free() {
                    0.0
                } else {
                    (f64::from(mv.code()) * dj).max(0.0)
                };
                breakers.push((j, dj, dj_eff / aa));
            }
        }
        breakers
    }

    pub(in crate::lp) fn compute_pivot_row_sifted(&mut self) {
        let (n, wn) = (self.model.num_cols(), self.sift.work_cols.len());
        let est_work: usize = self
            .ftran
            .rho
            .indices
            .iter()
            .map(|&r| self.sift.csr.starts[r + 1] - self.sift.csr.starts[r])
            .sum();
        if wn > 0 && est_work.saturating_mul(3) >= wn {
            self.compute_pivot_row_sifted_dense(wn);
        } else {
            self.compute_pivot_row_sifted_sparse();
        }
        for (&r, &rho_r) in self.ftran.rho.indices.iter().zip(&self.ftran.rho.values) {
            let logical = n + r;
            if self.basis.move_dir[logical].is_active() {
                self.pricing.row_alpha_vals[logical] = -rho_r;
                self.pricing.row_alpha_idx.push(logical);
            }
        }
    }

    fn compute_pivot_row_sifted_dense(&mut self, wn: usize) {
        self.meta.solve_telemetry.pricing_dense_pivots = self
            .meta
            .solve_telemetry
            .pricing_dense_pivots
            .saturating_add(1);
        let (rs, rc, rv) = (
            &self.sift.csr.starts,
            &self.sift.csr.cols,
            &self.sift.csr.vals,
        );
        let alpha_w = &mut self.sift.alpha_work[..wn];
        alpha_w.fill(0.0);
        for (&r, &rho_r) in self.ftran.rho.indices.iter().zip(&self.ftran.rho.values) {
            for (&k_u32, &val) in rc[rs[r]..rs[r + 1]].iter().zip(&rv[rs[r]..rs[r + 1]]) {
                alpha_w[k_u32 as usize] += rho_r * val;
            }
        }
        let (work_cols, move_dir, row_alpha_vals) = (
            &self.sift.work_cols,
            &self.basis.move_dir,
            &mut self.pricing.row_alpha_vals,
        );
        let mut k = 0usize;
        while k + 8 <= wn {
            let blk = &alpha_w[k..k + 8];
            if blk.iter().any(|&v| v != 0.0) {
                for (off, &v) in blk.iter().enumerate() {
                    if v != 0.0 {
                        let c = work_cols[k + off];
                        if move_dir[c].is_active() {
                            row_alpha_vals[c] = v;
                            self.pricing.row_alpha_idx.push(c);
                        }
                    }
                }
            }
            k += 8;
        }
        for (idx, &v) in alpha_w.iter().enumerate().skip(k) {
            if v != 0.0 {
                let c = work_cols[idx];
                if move_dir[c].is_active() {
                    row_alpha_vals[c] = v;
                    self.pricing.row_alpha_idx.push(c);
                }
            }
        }
    }

    fn compute_pivot_row_sifted_sparse(&mut self) {
        self.meta.solve_telemetry.pricing_sparse_pivots = self
            .meta
            .solve_telemetry
            .pricing_sparse_pivots
            .saturating_add(1);
        self.pricing.row_alpha_stamp = self.pricing.row_alpha_stamp.wrapping_add(1);
        if self.pricing.row_alpha_stamp == 0 {
            self.pricing.row_alpha_mark.fill(0);
            self.pricing.row_alpha_stamp = 1;
        }
        let stamp = self.pricing.row_alpha_stamp;
        let (rs, rc, rv) = (
            &self.sift.csr.starts,
            &self.sift.csr.cols,
            &self.sift.csr.vals,
        );
        let work_cols = &self.sift.work_cols;
        for (&r, &rho_r) in self.ftran.rho.indices.iter().zip(&self.ftran.rho.values) {
            for (&k_u32, &val) in rc[rs[r]..rs[r + 1]].iter().zip(&rv[rs[r]..rs[r + 1]]) {
                let c = work_cols[k_u32 as usize];
                if !self.basis.move_dir[c].is_active() {
                    continue;
                }
                let contrib = rho_r * val;
                if self.pricing.row_alpha_mark[c] == stamp {
                    self.pricing.row_alpha_vals[c] += contrib;
                } else {
                    self.pricing.row_alpha_mark[c] = stamp;
                    self.pricing.row_alpha_vals[c] = contrib;
                    self.pricing.row_alpha_idx.push(c);
                }
            }
        }
    }
}

#[inline]
fn cmp_score(a: (usize, f64), b: (usize, f64)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

#[cfg(test)]
mod tests {
    use super::SiftingPolicy;
    use crate::lp::dual_simplex::solve_dual_simplex;
    use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, csr_to_csc};
    use crate::problem::ObjSense;

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() >> 17) as usize % bound
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn build_lp_from_cols(
        m: usize,
        cols: &[Vec<(usize, f64)>],
        obj: Vec<f64>,
        col_lb: Vec<f64>,
        col_ub: Vec<f64>,
        row_lhs: Vec<f64>,
        row_rhs: Vec<f64>,
    ) -> LpProblem {
        let n = cols.len();
        let mut row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for (j, col) in cols.iter().enumerate() {
            for &(r, v) in col {
                row_entries[r].push((j, v));
            }
        }
        let mut row_starts = Vec::with_capacity(m + 1);
        let (mut row_cols, mut row_vals) = (Vec::new(), Vec::new());
        row_starts.push(0);
        for entries in &row_entries {
            for &(c, v) in entries {
                row_cols.push(c);
                row_vals.push(v);
            }
            row_starts.push(row_cols.len());
        }
        let (col_starts, col_rows, col_vals) = csr_to_csc(m, n, &row_starts, &row_cols, &row_vals);
        LpProblem {
            num_cols: n,
            num_rows: m,
            orig_sense: ObjSense::Minimize,
            min_obj_offset: 0.0,
            trivially_infeasible: false,
            obj,
            col_lb,
            col_ub,
            row_lhs,
            row_rhs,
            col_starts,
            col_rows,
            col_vals,
            row_starts,
            row_cols,
            row_vals,
            orig_row_map: (0..m).map(Some).collect(),
        }
    }

    fn solve_non_sifted_reference(lp: &LpProblem, cfg: &LpConfig) -> LpSolution {
        let ref_cfg = LpConfig {
            sifting: SiftingPolicy::Disabled,
            ..cfg.clone()
        };
        solve_dual_simplex(lp, None, &ref_cfg)
    }

    fn assert_primal_and_safe_dual_valid(lp: &LpProblem, sol: &LpSolution) {
        assert_eq!(sol.status, LpStatus::Optimal);
        for j in 0..lp.num_cols {
            let x = sol.primal[j];
            assert!(
                x >= lp.col_lb[j] - 1e-6 && x <= lp.col_ub[j] + 1e-6,
                "col {j} out of bounds: {x} not in [{}, {}]",
                lp.col_lb[j],
                lp.col_ub[j]
            );
        }
        for r in 0..lp.num_rows {
            let act: f64 = (lp.row_starts[r]..lp.row_starts[r + 1])
                .map(|p| lp.row_vals[p] * sol.primal[lp.row_cols[p]])
                .sum();
            assert!(
                act >= lp.row_lhs[r] - 1e-6 && act <= lp.row_rhs[r] + 1e-6,
                "row {r} violated: act={act} not in [{}, {}]",
                lp.row_lhs[r],
                lp.row_rhs[r]
            );
        }
        assert!(
            sol.safe_dual_bound.is_some(),
            "optimal LP must have safe dual"
        );
        if let Some(sd) = sol.safe_dual_bound {
            assert!(
                sd.0 <= sol.obj_value + 1e-7 * (1.0 + sol.obj_value.abs()),
                "safe dual {} exceeded primal obj {}",
                sd.0,
                sol.obj_value
            );
        }
    }

    fn make_wide_set_partitioning(m: usize, n: usize, seed: u64) -> LpProblem {
        let mut rng = Lcg(seed);
        let (mut cols, mut obj) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for r in 0..m {
            cols.push(vec![(r, 1.0)]);
            obj.push(50.0 + (r as f64) * 0.1);
        }
        for j in m..n {
            let k = 2 + rng.next_usize(4);
            let mut rows = Vec::with_capacity(k);
            while rows.len() < k {
                let r = rng.next_usize(m);
                if !rows.contains(&r) {
                    rows.push(r);
                }
            }
            rows.sort_unstable();
            cols.push(rows.into_iter().map(|r| (r, 1.0)).collect());
            let tail_discount = if j > n * 3 / 4 { 0.45 } else { 1.0 };
            obj.push((2.0 + 18.0 * rng.next_f64()) * tail_discount);
        }
        build_lp_from_cols(
            m,
            &cols,
            obj,
            vec![0.0; n],
            vec![1.0; n],
            vec![1.0; m],
            vec![1.0; m],
        )
    }

    #[test]
    fn sift_matches_non_sifted_on_wide_inequality_lp() {
        let (m, n) = (20, 2_200);
        let mut rng = Lcg(101);
        let (mut cols, mut obj) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for j in 0..n {
            let k = 2 + rng.next_usize(4);
            let mut rows = Vec::with_capacity(k);
            while rows.len() < k {
                let r = rng.next_usize(m);
                if !rows.contains(&r) {
                    rows.push(r);
                }
            }
            rows.sort_unstable();
            cols.push(
                rows.into_iter()
                    .map(|r| (r, 1.0 + (rng.next_usize(3) as f64)))
                    .collect(),
            );
            obj.push((if j > 1_800 { 0.5 } else { 3.0 }) + 10.0 * rng.next_f64());
        }
        let lp = build_lp_from_cols(
            m,
            &cols,
            obj,
            vec![0.0; n],
            vec![2.0; n],
            vec![3.0; m],
            vec![f64::INFINITY; m],
        );
        let cfg = LpConfig::default();
        let (sift_sol, ref_sol) = (
            solve_dual_simplex(&lp, None, &cfg),
            solve_non_sifted_reference(&lp, &cfg),
        );
        assert_primal_and_safe_dual_valid(&lp, &sift_sol);
        assert_eq!(ref_sol.status, LpStatus::Optimal);
        assert!(
            (sift_sol.obj_value - ref_sol.obj_value).abs() <= 1e-8,
            "sift obj {} != ref obj {}",
            sift_sol.obj_value,
            ref_sol.obj_value
        );
    }

    #[test]
    fn sift_matches_non_sifted_on_wide_set_partitioning_equality_lp() {
        let lp = make_wide_set_partitioning(24, 2_400, 202);
        let cfg = LpConfig::default();
        let (sift_sol, ref_sol) = (
            solve_dual_simplex(&lp, None, &cfg),
            solve_non_sifted_reference(&lp, &cfg),
        );
        assert_primal_and_safe_dual_valid(&lp, &sift_sol);
        assert_eq!(ref_sol.status, LpStatus::Optimal);
        assert!(
            (sift_sol.obj_value - ref_sol.obj_value).abs() <= 1e-8,
            "sift obj {} != ref obj {}",
            sift_sol.obj_value,
            ref_sol.obj_value
        );
    }

    #[test]
    fn sift_matches_non_sifted_on_degenerate_wide_lp() {
        let (m, n) = (32, 2_500);
        let mut rng = Lcg(303);
        let (mut cols, mut obj) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for r in 0..m / 2 {
            cols.push(vec![(r, 1.0)]);
            obj.push(10.0);
        }
        for j in (m / 2)..n {
            let (r1, r2, r3) = (
                rng.next_usize(m / 2),
                m / 2 + rng.next_usize(m / 2),
                m / 2 + rng.next_usize(m / 2),
            );
            let mut col = vec![(r1, 1.0)];
            if r2 != r3 {
                col.push((r2, 1.0));
                col.push((r3, -1.0));
            }
            col.sort_by_key(|&(r, _)| r);
            cols.push(col);
            obj.push((rng.next_usize(5) as f64) + if j > 2_000 { 0.0 } else { 2.0 });
        }
        let mut rhs = vec![1.0; m / 2];
        rhs.extend(std::iter::repeat_n(0.0, m - m / 2));
        let lp = build_lp_from_cols(m, &cols, obj, vec![0.0; n], vec![1.0; n], rhs.clone(), rhs);
        let cfg = LpConfig::default();
        let (sift_sol, ref_sol) = (
            solve_dual_simplex(&lp, None, &cfg),
            solve_non_sifted_reference(&lp, &cfg),
        );
        assert_primal_and_safe_dual_valid(&lp, &sift_sol);
        assert_eq!(ref_sol.status, LpStatus::Optimal);
        assert!(
            (sift_sol.obj_value - ref_sol.obj_value).abs() <= 1e-8,
            "sift obj {} != ref obj {}",
            sift_sol.obj_value,
            ref_sol.obj_value
        );
    }

    #[test]
    fn sift_detects_infeasible_and_unbounded_wide_lps() {
        let (m, n) = (20, 2_100);
        let mut rng = Lcg(404);
        let (mut cols, mut obj) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..n {
            let (r1, r2) = (1 + rng.next_usize(m - 1), 1 + rng.next_usize(m - 1));
            let mut col = vec![(r1, 1.0)];
            if r2 != r1 {
                col.push((r2, 1.0));
                col.sort_by_key(|&(r, _)| r);
            }
            cols.push(col);
            obj.push(1.0 + 5.0 * rng.next_f64());
        }
        let eq_infeas = build_lp_from_cols(
            m,
            &cols,
            obj,
            vec![0.0; n],
            vec![1.0; n],
            vec![1.0; m],
            vec![1.0; m],
        );
        let cfg = LpConfig::default();
        let inf_sol = solve_dual_simplex(&eq_infeas, None, &cfg);
        assert_eq!(inf_sol.status, LpStatus::Infeasible);
        assert!(inf_sol.farkas_ray.is_some());

        let mut ub_cols = Vec::with_capacity(n);
        let mut ub_obj = Vec::with_capacity(n);
        let mut col_ub = vec![1.0; n];
        for j in 0..n {
            ub_cols.push(vec![(j % m, 1.0)]);
            ub_obj.push(1.0 + (j % 7) as f64);
        }
        ub_obj[n - 1] = -5.0;
        col_ub[n - 1] = f64::INFINITY;
        let unbounded_lp = build_lp_from_cols(
            m,
            &ub_cols,
            ub_obj,
            vec![0.0; n],
            col_ub,
            vec![0.0; m],
            vec![f64::INFINITY; m],
        );
        assert_eq!(
            solve_dual_simplex(&unbounded_lp, None, &cfg).status,
            LpStatus::Unbounded
        );
        assert_eq!(
            solve_non_sifted_reference(&unbounded_lp, &cfg).status,
            LpStatus::Unbounded
        );
    }

    #[test]
    fn sift_is_bit_exact_deterministic_and_warm_start_sound() {
        let lp = make_wide_set_partitioning(20, 2_200, 505);
        let cfg = LpConfig::default();
        let sol_a = solve_dual_simplex(&lp, None, &cfg);
        let sol_b = solve_dual_simplex(&lp, None, &cfg);

        assert_primal_and_safe_dual_valid(&lp, &sol_a);
        assert_eq!(sol_a.obj_value.to_bits(), sol_b.obj_value.to_bits());
        assert_eq!(
            sol_a.safe_dual_bound.map(|d| d.0.to_bits()),
            sol_b.safe_dual_bound.map(|d| d.0.to_bits())
        );
        assert_eq!(sol_a.iters, sol_b.iters);
        assert_eq!(sol_a.primal, sol_b.primal);

        let branch_col = sol_a.primal.iter().position(|&x| x > 1e-3);
        assert!(branch_col.is_some(), "solution must have positive variable");
        let Some(branch_col) = branch_col else {
            return;
        };
        let mut child_ub = lp.col_ub.clone();
        child_ub[branch_col] = 0.0;

        let mut solver = DualSimplexSolver::new(&lp, cfg.use_scaling);
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        let child_sift = solver.solve_with_bounds(&lp.col_lb, &child_ub, Some(&root.basis), &cfg);
        let probe = solver.probe_with_snapshot(&lp.col_lb, &child_ub, None, &root.basis, &cfg);

        let ref_cfg = LpConfig {
            sifting: SiftingPolicy::Disabled,
            ..cfg.clone()
        };
        let mut ref_solver = DualSimplexSolver::new(&lp, ref_cfg.use_scaling);
        let child_ref =
            ref_solver.solve_with_bounds(&lp.col_lb, &child_ub, Some(&root.basis), &ref_cfg);

        assert_eq!(child_sift.status, child_ref.status);
        assert_eq!(probe.status, child_ref.status);
        if child_sift.status == LpStatus::Optimal {
            assert!(
                (child_sift.obj_value - child_ref.obj_value).abs() <= 1e-8,
                "warm child sift {} != ref {}",
                child_sift.obj_value,
                child_ref.obj_value
            );
            assert!(
                (probe.obj_value - child_ref.obj_value).abs() <= 1e-8,
                "probe sift {} != ref {}",
                probe.obj_value,
                child_ref.obj_value
            );
        }
    }
}
