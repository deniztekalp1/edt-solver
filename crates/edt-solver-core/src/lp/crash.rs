//! Sparse-column-first triangular crash basis with active-degree pivot selection
//! for cold-start Dual Simplex.
//!
//! Builds an exact block lower-triangular (guaranteed nonsingular, zero-fill) crash basis
//! by replacing fixed equality-row logicals with sparse structural columns.
//!
//! Candidate columns are ordered by `(priority_class, col_len, |cost|, col_idx)` so sparse,
//! low-cost columns enter the basis first instead of letting dense columns jump ahead on
//! low-degree rows. At each step, the candidate column must have zero nonzeros in all
//! previously pivoted rows (`row_marked`), preserving strict lower-triangularity under
//! row/column permutation. Among eligible unmarked pivot rows satisfying the stability
//! threshold `|a_rj| >= 0.1 * max_i |a_ij|`, we choose the row with minimum active column
//! degree (`row_deg[r]`), breaking ties by largest `|a_rj|` and then smallest row index.

use std::cmp::Ordering;

use crate::lp::dual_simplex::DualSimplexSolver;
use crate::lp::model::ScaledLpModel;
use crate::lp::ratio_test::MoveDir;
use crate::lp::{VarStatus, default_nonbasic_status};

const MAX_CRASH_COL_LEN: usize = 32;
const ZERO_TOL: f64 = 1e-12;
const MIN_PIVOT_COL_MAX: f64 = 1e-9;
const PIVOT_REL_TOL: f64 = 0.1;

/// Eligible crash candidate: `(priority_class, col_len, |cost|, col_idx)`.
type CrashCandidate = (u8, usize, f64, usize);

/// Selects the unmarked eligible pivot row in column `j` with minimum `row_deg[r]`,
/// breaking ties by largest `|a_rj|`, then smallest row index `r`.
fn select_ltssf_pivot_row(
    col_rows: &[usize],
    col_vals: &[f64],
    is_eq_row: &[bool],
    row_deg: &[usize],
    class: u8,
    piv_thresh: f64,
) -> Option<usize> {
    let mut best: Option<(usize, usize, f64)> = None;
    for (&r, &v) in col_rows.iter().zip(col_vals.iter()) {
        if !is_eq_row[r] && class != 0 {
            continue;
        }
        let a = v.abs();
        if a < piv_thresh {
            continue;
        }
        let deg = row_deg[r];
        let better = match best {
            None => true,
            Some((br, bdeg, ba)) => match deg.cmp(&bdeg) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => match a.total_cmp(&ba) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => r < br,
                },
            },
        };
        if better {
            best = Some((r, deg, a));
        }
    }
    best.map(|(r, _, _)| r)
}

/// Deactivates all remaining active candidate columns touching newly marked row `pivot_row`
/// and decrements `row_deg` for their rows so subsequent choices see exact live degrees.
fn deactivate_blocked_cols(
    model: &ScaledLpModel,
    pivot_row: usize,
    col_active: &mut [bool],
    row_deg: &mut [usize],
) {
    let (row_starts, row_cols, row_vals) = (model.row_starts(), model.row_cols(), model.row_vals());
    let (col_starts, col_rows, col_vals) = (model.col_starts(), model.col_rows(), model.col_vals());
    for rpos in row_starts[pivot_row]..row_starts[pivot_row + 1] {
        if row_vals[rpos].abs() <= ZERO_TOL {
            continue;
        }
        let k = row_cols[rpos] as usize;
        if !col_active[k] {
            continue;
        }
        col_active[k] = false;
        for cpos in col_starts[k]..col_starts[k + 1] {
            if col_vals[cpos].abs() > ZERO_TOL {
                row_deg[col_rows[cpos]] = row_deg[col_rows[cpos]].saturating_sub(1);
            }
        }
    }
}

#[inline]
fn is_fixed_bounds(l: f64, u: f64) -> bool {
    l.is_finite() && u.is_finite() && (u - l).abs() <= ZERO_TOL
}

impl DualSimplexSolver {
    /// Collects eligible sparse structural columns, marks `col_active`, and initializes `row_deg`.
    ///
    /// Only columns with at least one numerically strong eligible pivot row are included, and
    /// candidates are ordered by `(class, col_len, |cost|, col_idx)` so sparser, lower-cost
    /// structural columns are considered first while live `row_deg` steers pivot row choice away
    /// from dense linking rows.
    fn collect_crash_candidates(
        &self,
        is_eq_row: &[bool],
        col_active: &mut [bool],
        row_deg: &mut [usize],
    ) -> Vec<CrashCandidate> {
        let n = self.model.num_cols();
        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        let has_unbounded_struct =
            (0..n).any(|j| !self.lb[j].is_finite() || !self.ub[j].is_finite());

        let mut cands: Vec<CrashCandidate> = Vec::new();
        for j in 0..n {
            if is_fixed_bounds(self.lb[j], self.ub[j]) {
                continue;
            }
            let start = col_starts[j];
            let end = col_starts[j + 1];
            let col_len = end - start;
            if col_len == 0 || col_len > MAX_CRASH_COL_LEN {
                continue;
            }
            let is_free = !self.lb[j].is_finite() && !self.ub[j].is_finite();
            let abs_c = self.cost[j].abs();
            if has_unbounded_struct && !is_free && abs_c > ZERO_TOL {
                continue;
            }
            let class = if is_free {
                0
            } else if abs_c <= ZERO_TOL {
                1
            } else {
                2
            };

            let mut max_abs = 0.0_f64;
            for &v in &col_vals[start..end] {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs <= MIN_PIVOT_COL_MAX {
                continue;
            }
            let piv_thresh = PIVOT_REL_TOL * max_abs;
            let has_eligible_pivot = col_rows[start..end]
                .iter()
                .zip(col_vals[start..end].iter())
                .any(|(&r, &v)| (is_eq_row[r] || class == 0) && v.abs() >= piv_thresh);
            if !has_eligible_pivot {
                continue;
            }

            col_active[j] = true;
            for pos in start..end {
                if col_vals[pos].abs() > ZERO_TOL {
                    row_deg[col_rows[pos]] += 1;
                }
            }
            cands.push((class, col_len, abs_c, j));
        }

        cands.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        cands
    }

    /// Builds an exact block lower-triangular (guaranteed nonsingular, zero-fill) crash basis
    /// on cold starts by replacing fixed equality-row logicals with sparse structural columns,
    /// ordering candidates by column sparsity and selecting pivot rows by minimum active degree.
    ///
    /// Preserves dual feasibility on models with one-sided variables by restricting crash pivots
    /// to zero-cost or free structural columns whenever unbounded structural bounds exist.
    ///
    /// Returns the number of structural columns placed into the crash basis.
    pub(super) fn apply_triangular_crash_basis(&mut self) -> usize {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());

        let mut is_eq_row = vec![false; m];
        let mut eq_count = 0usize;
        for (r, slot) in is_eq_row.iter_mut().enumerate() {
            if is_fixed_bounds(self.lb[n + r], self.ub[n + r]) {
                *slot = true;
                eq_count += 1;
            }
        }
        if eq_count == 0 {
            return 0;
        }

        let mut col_active = vec![false; n];
        let mut row_deg = vec![0usize; m];
        let cands = self.collect_crash_candidates(&is_eq_row, &mut col_active, &mut row_deg);
        if cands.is_empty() {
            return 0;
        }

        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        let mut row_marked = vec![false; m];
        let mut placed = 0usize;
        for (class, _, _, j) in cands {
            if !col_active[j] {
                continue;
            }
            col_active[j] = false;

            let start = col_starts[j];
            let end = col_starts[j + 1];
            let mut max_abs = 0.0_f64;
            let mut touches_marked = false;
            for pos in start..end {
                let a = col_vals[pos].abs();
                if a <= ZERO_TOL {
                    continue;
                }
                let r = col_rows[pos];
                row_deg[r] = row_deg[r].saturating_sub(1);
                if row_marked[r] {
                    touches_marked = true;
                }
                if a > max_abs {
                    max_abs = a;
                }
            }
            if touches_marked || max_abs <= MIN_PIVOT_COL_MAX {
                continue;
            }

            let Some(r) = select_ltssf_pivot_row(
                &col_rows[start..end],
                &col_vals[start..end],
                &is_eq_row,
                &row_deg,
                class,
                PIVOT_REL_TOL * max_abs,
            ) else {
                continue;
            };

            row_marked[r] = true;
            let logical = n + r;
            self.basic_vars[r] = j;
            self.var_status[j] = VarStatus::basic(r);
            self.move_dir[j] = MoveDir::Blocked;
            let log_st = default_nonbasic_status(self.lb[logical], self.ub[logical], 0.0);
            self.var_status[logical] = log_st;
            self.move_dir[logical] = MoveDir::from_status(log_st);
            placed += 1;

            deactivate_blocked_cols(&self.model, r, &mut col_active, &mut row_deg);
        }
        placed
    }
}

#[cfg(test)]
mod tests {
    use crate::ColIdx;
    use crate::lp::dual_simplex::RefactorCause;
    use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus, VarStatus};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    /// Builds a coupled equality matrix with 1 dense linking equality row (coeff 2.0 on every
    /// column) and `k` sparse equality rows (coeff 1.0 on one column each), plus 1 extra column
    /// touching the dense row and an inequality row (so it has `col_len = 2`, same as cols 0..k).
    ///
    /// A naive largest-|a_rj| crash pivots column 0 on the dense linking row (2.0 > 1.0),
    /// blocking all remaining columns (1 pivot total). Active-degree row selection avoids the
    /// dense row and places all `k + 1` triangular pivots with zero fill.
    fn build_coupled_dense_plus_sparse_eq_lp(k: usize, unbounded: bool) -> LpProblem {
        let num_cols = k + 1;
        let mut vars = Vec::with_capacity(num_cols);
        for j in 0..num_cols {
            vars.push(Variable {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: if unbounded { f64::INFINITY } else { 10.0 },
                obj: if unbounded { 0.0 } else { 1.0 + j as f64 },
            });
        }

        let mut rows = Vec::with_capacity(k + 2);
        rows.push(ConstraintRow {
            name: "dense_eq".to_string(),
            sense: RowSense::Eq,
            lhs: (2 * num_cols) as f64,
            rhs: (2 * num_cols) as f64,
            cols: (0..num_cols).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![2.0; num_cols],
        });
        for i in 0..k {
            rows.push(ConstraintRow {
                name: format!("sparse_eq_{i}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(i as u32)],
                vals: vec![1.0],
            });
        }
        rows.push(ConstraintRow {
            name: "tail_ineq".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 10.0,
            cols: vec![ColIdx(k as u32)],
            vals: vec![1.0],
        });

        let prob = MipProblem::new(
            "ltssf_coupled_eq".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn active_deg_row_select_avoids_dense_row_and_preserves_triangularity_and_dual_feasibility() {
        for unbounded in [false, true] {
            let k = 12usize;
            let lp = build_coupled_dense_plus_sparse_eq_lp(k, unbounded);
            let cfg = LpConfig {
                use_scaling: false,
                ..LpConfig::default()
            };
            let mut solver = DualSimplexSolver::new(&lp, false);
            solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);

            let placed = solver.apply_triangular_crash_basis();
            assert_eq!(
                placed,
                k + 1,
                "active-degree pivot selection must place all {} structural pivots (naive largest-|a| places only 1), unbounded={unbounded}",
                k + 1
            );

            let n = lp.num_cols;
            for i in 0..k {
                assert_eq!(solver.basic_vars[i + 1], i);
                assert_eq!(solver.var_status[i], VarStatus::basic(i + 1));
                assert!(!solver.var_status[n + i + 1].is_basic());
            }
            assert_eq!(solver.basic_vars[0], k);
            assert_eq!(solver.var_status[k], VarStatus::basic(0));
            assert!(!solver.var_status[n].is_basic());

            solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
            assert_eq!(solver.solve_telemetry.singular_rebuilds, 0);
            solver.align_nonbasic_statuses();
            assert!(
                solver.max_dual_infeas() <= solver.dual_tol(),
                "crash basis must remain dual feasible (unbounded={unbounded}), got {}",
                solver.max_dual_infeas()
            );

            let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
            assert_eq!(sol.status, LpStatus::Optimal);
            for (j, &xj) in sol.primal.iter().enumerate() {
                assert!((xj - 1.0).abs() <= 1e-9, "x[{j}] = {xj}, expected 1.0");
            }
        }
    }

    #[test]
    fn sparse_col_ordering_places_sparse_column_before_denser_low_deg_column() {
        // Col 0 is dense (len 6) and touches a degree-1 equality row (row 0) plus shared
        // equality row 1. Col 1 is sparse (len 1) and touches only row 1 (degree 2).
        // Under col_len-first ordering, col 1 enters row 1 first (blocking col 0), keeping
        // the crash basis sparse rather than letting the dense col 0 jump ahead on row 0.
        let vars = vec![
            Variable {
                name: "x_dense".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
            Variable {
                name: "x_sparse".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
        ];
        let mut rows = vec![
            ConstraintRow {
                name: "eq_deg1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            },
            ConstraintRow {
                name: "eq_shared".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        for i in 0..4 {
            rows.push(ConstraintRow {
                name: format!("ineq_{i}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 10.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            });
        }
        let prob = MipProblem::new(
            "sparse_first_order".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);

        let placed = solver.apply_triangular_crash_basis();
        assert_eq!(placed, 1);
        assert_eq!(
            solver.basic_vars[1], 1,
            "sparse col 1 must enter row 1 first"
        );
        assert!(
            !solver.var_status[0].is_basic(),
            "dense col 0 must be blocked after row 1 is marked"
        );

        solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
        assert_eq!(solver.solve_telemetry.singular_rebuilds, 0);
        solver.align_nonbasic_statuses();
        assert!(solver.max_dual_infeas() <= solver.dual_tol());
    }

    #[test]
    fn crash_accepts_columns_up_to_len_32_and_preserves_unbounded_cost_guard() {
        let m = 32usize;
        let vars = vec![
            Variable {
                name: "x_zero_cost_len24".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 0.0,
            },
            Variable {
                name: "x_nonzero_cost_unbd".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 5.0,
            },
        ];
        let mut rows = Vec::with_capacity(m);
        for r in 0..m {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            if r < 24 {
                cols.push(ColIdx(0));
                vals.push(1.0);
            }
            if r >= 24 {
                cols.push(ColIdx(1));
                vals.push(1.0);
            }
            rows.push(ConstraintRow {
                name: format!("eq_{r}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols,
                vals,
            });
        }
        let prob = MipProblem::new(
            "ltssf_len32_guard".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);

        let placed = solver.apply_triangular_crash_basis();
        assert_eq!(
            placed, 1,
            "col 0 (len 24, cost 0) must be placed while col 1 (nonzero cost, unbounded) is skipped"
        );
        assert!(solver.var_status[0].is_basic());
        assert!(!solver.var_status[1].is_basic());

        solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
        assert_eq!(solver.solve_telemetry.singular_rebuilds, 0);
        solver.align_nonbasic_statuses();
        assert!(solver.max_dual_infeas() <= solver.dual_tol());
    }
}
