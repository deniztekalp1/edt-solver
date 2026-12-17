//! Dual Simplex leaving-row pricing and adaptive dense/sparse pivot-row (`alpha_p`) evaluation.

use crate::lp::{DualSimplexSolver, VarStatus};

impl DualSimplexSolver {
    pub(super) fn rebuild_infeas_rows(&mut self) {
        let p_tol = self.config.primal_tol;
        self.infeas_rows.clear();
        self.in_infeas.fill(false);
        for p in 0..self.model.num_rows() {
            debug_assert_eq!(
                self.basic_lb[p].to_bits(),
                self.lb[self.basic_vars[p]].to_bits()
            );
            debug_assert_eq!(
                self.basic_ub[p].to_bits(),
                self.ub[self.basic_vars[p]].to_bits()
            );
            let x = self.x_basic[p];
            if x < self.basic_lb[p] - p_tol || x > self.basic_ub[p] + p_tol {
                self.in_infeas[p] = true;
                self.infeas_rows.push(p);
            }
        }
    }

    #[inline]
    pub(super) fn track_infeas_row(&mut self, p: usize) {
        if self.in_infeas[p] {
            return;
        }
        let p_tol = self.config.primal_tol;
        let x = self.x_basic[p];
        if x < self.basic_lb[p] - p_tol || x > self.basic_ub[p] + p_tol {
            self.in_infeas[p] = true;
            self.infeas_rows.push(p);
        }
    }

    pub(super) fn select_leaving_row(&mut self) -> Option<(usize, f64, f64)> {
        let p_tol = self.config.primal_tol;
        let mut best_p: Option<usize> = None;
        let mut best_sign = 0.0_f64;
        let mut best_viol = 0.0_f64;
        let mut best_score = 0.0_f64;

        let mut idx = 0usize;
        while idx < self.infeas_rows.len() {
            let row_p = self.infeas_rows[idx];
            let x_val = self.x_basic[row_p];
            let lb_v = self.basic_lb[row_p];
            let ub_v = self.basic_ub[row_p];
            let (viol, sign) = if x_val < lb_v - p_tol {
                (lb_v - x_val, -1.0)
            } else if x_val > ub_v + p_tol {
                (x_val - ub_v, 1.0)
            } else {
                self.in_infeas[row_p] = false;
                self.infeas_rows.swap_remove(idx);
                continue;
            };
            let score = (viol * viol) / self.dse_weights[row_p].max(1e-4);
            if score > best_score
                || (score.total_cmp(&best_score).is_eq() && best_p.is_none_or(|bp| row_p < bp))
            {
                best_score = score;
                best_p = Some(row_p);
                best_sign = sign;
                best_viol = viol;
            }
            idx += 1;
        }

        best_p.map(|p| (p, best_sign, best_viol))
    }

    /// Computes pivot row `alpha_p[j] = rho^T a_j` for all nonbasic `j` touching `supp(rho)`.
    ///
    /// Uses a branchless dense accumulator when CSR work touches a substantial share of columns,
    /// and a 1-byte `nb_active` filter on the hyper-sparse path to avoid 16-byte `VarStatus` misses.
    pub(super) fn compute_pivot_row(&mut self) {
        self.row_alpha_idx.clear();

        let n = self.model.num_cols();
        let row_starts = self.model.row_starts();
        let row_cols = self.model.row_cols();
        let row_vals = self.model.row_vals();

        let mut est_work = 0usize;
        for &r in &self.rho.indices {
            est_work += row_starts[r + 1] - row_starts[r];
        }

        if n > 0 && est_work.saturating_mul(3) >= n {
            self.compute_pivot_row_dense();
            return;
        }

        self.row_alpha_stamp = self.row_alpha_stamp.wrapping_add(1);
        if self.row_alpha_stamp == 0 {
            self.row_alpha_mark.fill(0);
            self.row_alpha_stamp = 1;
        }
        let stamp = self.row_alpha_stamp;

        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            for pos in row_starts[r]..row_starts[r + 1] {
                let c = row_cols[pos];
                debug_assert_eq!(
                    self.nb_active[c],
                    u8::from(!matches!(
                        self.var_status[c],
                        VarStatus::Basic(_) | VarStatus::Fixed
                    ))
                );
                if self.nb_active[c] == 0 {
                    continue;
                }
                let contrib = rho_r * row_vals[pos];
                if self.row_alpha_mark[c] == stamp {
                    self.row_alpha_vals[c] += contrib;
                } else {
                    self.row_alpha_mark[c] = stamp;
                    self.row_alpha_vals[c] = contrib;
                    self.row_alpha_idx.push(c);
                }
            }

            let logical = n + r;
            debug_assert_eq!(
                self.nb_active[logical],
                u8::from(!matches!(
                    self.var_status[logical],
                    VarStatus::Basic(_) | VarStatus::Fixed
                ))
            );
            if self.nb_active[logical] != 0 {
                self.row_alpha_mark[logical] = stamp;
                self.row_alpha_vals[logical] = -rho_r;
                self.row_alpha_idx.push(logical);
            }
        }
    }

    fn compute_pivot_row_dense(&mut self) {
        let n = self.model.num_cols();
        let row_starts = self.model.row_starts();
        let row_cols = self.model.row_cols();
        let row_vals = self.model.row_vals();
        self.row_alpha_vals[..n].fill(0.0);
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            for pos in row_starts[r]..row_starts[r + 1] {
                self.row_alpha_vals[row_cols[pos]] += rho_r * row_vals[pos];
            }
        }
        for c in 0..n {
            debug_assert_eq!(
                self.nb_active[c],
                u8::from(!matches!(
                    self.var_status[c],
                    VarStatus::Basic(_) | VarStatus::Fixed
                ))
            );
            if self.nb_active[c] != 0 && self.row_alpha_vals[c] != 0.0 {
                self.row_alpha_idx.push(c);
            }
        }
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let logical = n + r;
            debug_assert_eq!(
                self.nb_active[logical],
                u8::from(!matches!(
                    self.var_status[logical],
                    VarStatus::Basic(_) | VarStatus::Fixed
                ))
            );
            if self.nb_active[logical] != 0 {
                self.row_alpha_vals[logical] = -rho_r;
                self.row_alpha_idx.push(logical);
            }
        }
    }
}
