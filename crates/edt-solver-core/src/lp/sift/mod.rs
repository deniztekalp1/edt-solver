mod primal_devex;
mod workset;

use crate::lp::VarStatus;
use crate::lp::dual_simplex::{DualSimplexSolver, PhaseResult, RefactorCause};

pub(in crate::lp) use self::primal_devex::PrimalDevexOutcome;
use self::workset::ExcludedDualPricing;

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
        if let Some(cols) = work_cols {
            for &v in cols {
                self.in_ref[v] = !var_status[v].is_basic();
                self.weights[v] = DEVEX_MIN_WEIGHT;
            }
            for v in n_cols..total {
                self.in_ref[v] = !var_status[v].is_basic();
                self.weights[v] = DEVEX_MIN_WEIGHT;
            }
        } else {
            for (v, &st) in var_status.iter().enumerate().take(total) {
                self.in_ref[v] = !st.is_basic();
                self.weights[v] = DEVEX_MIN_WEIGHT;
            }
        }
        self.pivots_since_reset = 0;
        self.bad_weight_count = 0;
        self.initialized_len = total;
    }

    pub(super) fn register_added_cols(&mut self, cols: &[usize], total: usize) {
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
        let limit = (m.clamp(128, 512)) as u32;
        self.bad_weight_count >= DEVEX_BAD_RESET_LIMIT || self.pivots_since_reset >= limit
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
        let p_tol = solver.config.primal_tol;
        for e in &self.entries {
            let val = solver.var_status[e.var]
                .basic_pos()
                .map_or_else(|| solver.nonbasic_val(e.var), |p| solver.x_basic[p]);
            if val < e.orig_lb - p_tol || val > e.orig_ub + p_tol {
                return false;
            }
        }
        true
    }

    fn restore(&mut self, solver: &mut DualSimplexSolver) {
        if self.entries.is_empty() {
            return;
        }
        for e in self.entries.drain(..) {
            solver.lb[e.var] = e.orig_lb;
            solver.ub[e.var] = e.orig_ub;
            solver.cost[e.var] = e.orig_cost;
            if !solver.var_status[e.var].is_basic()
                && (e.orig_ub - e.orig_lb).abs() <= FIXED_BOUND_TOL
            {
                solver.set_var_status(e.var, VarStatus::FIXED);
            }
        }
        solver.max_abs_cost = self.orig_max_abs_cost;
        solver.sync_basic_bounds();
    }
}

#[derive(Debug, Default)]
pub(in crate::lp) struct SiftState {
    pub(in crate::lp) active: bool,
    pub(in crate::lp) work_cols: Vec<usize>,
    pub(super) in_work: Vec<bool>,
    pub(super) row_starts: Vec<usize>,
    pub(super) row_cols: Vec<u32>,
    pub(super) row_vals: Vec<f64>,
    pub(super) alpha_work: Vec<f64>,
    pub(in crate::lp) excluded_rhs: Vec<f64>,
    pub(in crate::lp) excluded_obj: f64,
    pub(in crate::lp) last_infeas_sign: f64,
    pub(super) full_dot: Vec<f64>,
    pub(super) score_buf: Vec<(usize, f64)>,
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
        self.row_starts.clear();
        self.row_cols.clear();
        self.row_vals.clear();
        self.devex.invalidate();
    }
}

enum PassAction {
    Continue { primal_ready: bool },
    Done(PhaseResult),
    FallbackFull,
}

impl DualSimplexSolver {
    #[inline]
    pub(in crate::lp) fn should_use_sifting(&self, obj_override: Option<&[f64]>) -> bool {
        if self.config.sifting == SiftingPolicy::Disabled || obj_override.is_some() {
            return false;
        }
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        m >= SIFT_MIN_ROWS && n >= SIFT_MIN_COLS && n >= m.saturating_mul(SIFT_MIN_ASPECT)
    }

    pub(in crate::lp) fn cold_start_basis_policy(
        &self,
        obj_override: Option<&[f64]>,
    ) -> ColdStartBasisPolicy {
        if self.should_use_sifting(obj_override) && self.has_nonzero_bounded_row() {
            ColdStartBasisPolicy::AllLogical
        } else {
            ColdStartBasisPolicy::TriangularCrash
        }
    }

    fn has_nonzero_bounded_row(&self) -> bool {
        let num_cols = self.model.num_cols();
        let num_rows = self.model.num_rows();
        for row in 0..num_rows {
            let logical = num_cols + row;
            let row_lb = self.lb[logical];
            let row_ub = self.ub[logical];
            if row_lb.is_finite() && row_ub.is_finite() && (row_lb > 1e-9 || row_ub < -1e-9) {
                return true;
            }
        }
        false
    }

    fn sift_try_activate_elastic(&mut self) -> ElasticSlacks {
        let mut elastic = ElasticSlacks::default();
        self.recompute_primal();
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let p_tol = self.config.primal_tol;
        let penalty_m = (1e3 * self.max_abs_cost).clamp(1e3, 1e6);

        for r in 0..m {
            let v = n + r;
            let orig_lb = self.lb[v];
            let orig_ub = self.ub[v];
            if !orig_lb.is_finite() || !orig_ub.is_finite() {
                continue;
            }
            let Some(p) = self.var_status[v].basic_pos() else {
                continue;
            };
            let s_r = self.x_basic[p];
            if s_r < orig_lb - p_tol {
                elastic.entries.push(ElasticEntry {
                    var: v,
                    orig_lb,
                    orig_ub,
                    orig_cost: self.cost[v],
                });
                self.lb[v] = s_r.min(0.0) - 10.0 * (1.0 + orig_lb.abs());
                self.cost[v] = -penalty_m;
            } else if s_r > orig_ub + p_tol {
                elastic.entries.push(ElasticEntry {
                    var: v,
                    orig_lb,
                    orig_ub,
                    orig_cost: self.cost[v],
                });
                self.ub[v] = s_r.max(0.0) + 10.0 * (1.0 + orig_ub.abs());
                self.cost[v] = penalty_m;
            }
        }

        if elastic.entries.is_empty() {
            return elastic;
        }
        elastic.orig_max_abs_cost = self.max_abs_cost;
        self.sync_basic_bounds();
        self.rebuild_infeas_rows();
        if self.select_leaving_row(false).is_some() {
            elastic.restore(self);
            self.rebuild_infeas_rows();
            return elastic;
        }
        self.max_abs_cost = self.max_abs_cost.max(penalty_m);
        self.recompute_duals();
        elastic
    }

    fn sift_solve_restricted_pass(
        &mut self,
        primal_reopt_ready: bool,
        cur_has_pos: &mut bool,
        eff_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
        is_probe: bool,
    ) -> PhaseResult {
        if primal_reopt_ready {
            let m = self.model.num_rows();
            let max_primal_iters = (m.saturating_mul(16) as u64).clamp(8_192, 65_536);
            match self.run_primal_devex_phase_ii(max_primal_iters, true) {
                PrimalDevexOutcome::Optimal => return PhaseResult::Optimal,
                PrimalDevexOutcome::IterationLimit => return PhaseResult::IterationLimit,
                PrimalDevexOutcome::TimeLimit => return PhaseResult::TimeLimit,
                PrimalDevexOutcome::NeedDualCleanup => {
                    return self.run_dual_phase_ii(true, eff_cutoff, obj_override, is_probe);
                }
                PrimalDevexOutcome::Fallback => {
                    self.repair_dual_infeas_nonbasic();
                    *cur_has_pos = true;
                }
            }
        }

        let dual_tol_scaled = self.dual_tol();
        if self.max_dual_infeas() > dual_tol_scaled {
            let p1 = self.run_dual_phase_i(*cur_has_pos);
            *cur_has_pos = true;
            if p1 != PhaseResult::Optimal {
                return p1;
            }
        }
        self.recompute_primal();
        *cur_has_pos = true;
        self.run_dual_phase_ii(true, eff_cutoff, obj_override, is_probe)
    }

    fn sift_handle_infeasible_pass(
        &mut self,
        pass: usize,
        add_cap: usize,
        elastic: &mut ElasticSlacks,
    ) -> PassAction {
        if self.last_farkas_ray.is_some() {
            elastic.restore(self);
            self.sift.clear_active();
            return PassAction::Done(PhaseResult::Infeasible);
        }
        let n = self.model.num_cols();
        let sign = self.sift.last_infeas_sign;
        let mut breakers = self.sift_price_excluded_farkas(sign);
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
        PassAction::Continue {
            primal_ready: false,
        }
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
            return PassAction::Continue { primal_ready: true };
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
        PassAction::Continue { primal_ready: true }
    }

    pub(in crate::lp) fn solve_sifted_phases(
        &mut self,
        has_positions: bool,
        is_probe: bool,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
    ) -> PhaseResult {
        let m = self.model.num_rows();
        let base_add_cap = (m / 2).clamp(512, 2_048);

        self.sift_init_or_refresh(has_positions);
        let mut elastic = if has_positions {
            ElasticSlacks::default()
        } else {
            self.sift_try_activate_elastic()
        };
        let mut cur_has_pos = has_positions;
        let mut primal_reopt_ready = elastic.is_active();

        for pass in 0..MAX_SIFT_PASSES {
            let add_cap = if pass >= 4 {
                base_add_cap.saturating_mul(2).min(4_096)
            } else {
                base_add_cap
            };
            let eff_cutoff = if elastic.is_active() {
                None
            } else {
                dual_cutoff
            };
            let p2 = self.sift_solve_restricted_pass(
                primal_reopt_ready,
                &mut cur_has_pos,
                eff_cutoff,
                obj_override,
                is_probe,
            );

            let action = match p2 {
                PhaseResult::DualCutoff => {
                    elastic.restore(self);
                    self.sift.clear_active();
                    PassAction::Done(PhaseResult::DualCutoff)
                }
                PhaseResult::TimeLimit | PhaseResult::IterationLimit => {
                    if elastic.is_active() {
                        elastic.restore(self);
                        self.sift.clear_active();
                        self.recompute_duals();
                    } else {
                        self.sift.clear_active();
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
                PassAction::Continue { primal_ready } => primal_reopt_ready = primal_ready,
                PassAction::Done(res) => return res,
                PassAction::FallbackFull => break,
            }
        }

        elastic.restore(self);
        self.sift_fallback_full(true, is_probe, dual_cutoff, obj_override)
    }

    fn sift_fallback_full(
        &mut self,
        has_positions: bool,
        is_probe: bool,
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
        let dual_tol_scaled = self.dual_tol();
        if self.max_dual_infeas() > dual_tol_scaled {
            let p1 = self.run_dual_phase_i(has_positions);
            if p1 != PhaseResult::Optimal {
                return p1;
            }
        }
        self.recompute_primal();
        self.run_dual_phase_ii(true, dual_cutoff, obj_override, is_probe)
    }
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
        let mut row_cols = Vec::new();
        let mut row_vals = Vec::new();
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
            let mut act = 0.0;
            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                act += lp.row_vals[pos] * sol.primal[lp.row_cols[pos]];
            }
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
        let mut cols = Vec::with_capacity(n);
        let mut obj = Vec::with_capacity(n);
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
        let mut cols = Vec::with_capacity(n);
        let mut obj = Vec::with_capacity(n);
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
            let col = rows
                .into_iter()
                .map(|r| (r, 1.0 + (rng.next_usize(3) as f64)))
                .collect();
            cols.push(col);
            let base = if j > 1_800 { 0.5 } else { 3.0 };
            obj.push(base + 10.0 * rng.next_f64());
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
        let sift_sol = solve_dual_simplex(&lp, None, &cfg);
        let ref_sol = solve_non_sifted_reference(&lp, &cfg);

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
        let sift_sol = solve_dual_simplex(&lp, None, &cfg);
        let ref_sol = solve_non_sifted_reference(&lp, &cfg);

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
        let mut cols = Vec::with_capacity(n);
        let mut obj = Vec::with_capacity(n);
        for r in 0..m / 2 {
            cols.push(vec![(r, 1.0)]);
            obj.push(10.0);
        }
        for j in (m / 2)..n {
            let r1 = rng.next_usize(m / 2);
            let r2 = m / 2 + rng.next_usize(m / 2);
            let r3 = m / 2 + rng.next_usize(m / 2);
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
        let sift_sol = solve_dual_simplex(&lp, None, &cfg);
        let ref_sol = solve_non_sifted_reference(&lp, &cfg);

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
        let mut cols = Vec::with_capacity(n);
        let mut obj = Vec::with_capacity(n);
        for _ in 0..n {
            let r1 = 1 + rng.next_usize(m - 1);
            let r2 = 1 + rng.next_usize(m - 1);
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
            obj.clone(),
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
            let r = j % m;
            ub_cols.push(vec![(r, 1.0)]);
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
        let ub_sol = solve_dual_simplex(&unbounded_lp, None, &cfg);
        let ub_ref = solve_non_sifted_reference(&unbounded_lp, &cfg);
        assert_eq!(ub_sol.status, LpStatus::Unbounded);
        assert_eq!(ub_ref.status, LpStatus::Unbounded);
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
