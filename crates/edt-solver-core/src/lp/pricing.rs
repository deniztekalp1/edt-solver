//! Dual Simplex leaving-row pricing and adaptive dense/sparse pivot-row (`alpha_p`) evaluation.

use crate::lp::DualSimplexSolver;
use crate::lp::ratio_test::status_move_dir;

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

    pub(super) fn select_leaving_row(&mut self, bland: bool) -> Option<(usize, f64, f64)> {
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
            let better = if bland {
                best_p.is_none_or(|bp| self.basic_vars[row_p] < self.basic_vars[bp])
            } else {
                score > best_score
                    || (score.total_cmp(&best_score).is_eq() && best_p.is_none_or(|bp| row_p < bp))
            };
            if better {
                best_score = score;
                best_p = Some(row_p);
                best_sign = sign;
                best_viol = viol;
            }
            idx += 1;
        }

        best_p.map(|p| (p, best_sign, best_viol))
    }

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
            self.solve_telemetry.pricing_dense_pivots =
                self.solve_telemetry.pricing_dense_pivots.saturating_add(1);
            self.compute_pivot_row_dense();
            return;
        }
        self.solve_telemetry.pricing_sparse_pivots =
            self.solve_telemetry.pricing_sparse_pivots.saturating_add(1);

        self.row_alpha_stamp = self.row_alpha_stamp.wrapping_add(1);
        if self.row_alpha_stamp == 0 {
            self.row_alpha_mark.fill(0);
            self.row_alpha_stamp = 1;
        }
        let stamp = self.row_alpha_stamp;

        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let start = row_starts[r];
            let end = row_starts[r + 1];
            for (&c_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                let c = c_u32 as usize;
                debug_assert_eq!(self.move_dir[c], status_move_dir(self.var_status[c]));
                if self.move_dir[c] == 0 {
                    continue;
                }
                let contrib = rho_r * val;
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
                self.move_dir[logical],
                status_move_dir(self.var_status[logical])
            );
            if self.move_dir[logical] != 0 {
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
        let alpha_vals = &mut self.row_alpha_vals[..n];
        alpha_vals.fill(0.0);
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let start = row_starts[r];
            let end = row_starts[r + 1];
            for (&c_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                alpha_vals[c_u32 as usize] += rho_r * val;
            }
        }
        let move_dir = &self.move_dir[..n];
        let mut c = 0usize;
        while c + 8 <= n {
            let block = &alpha_vals[c..c + 8];
            if block[0] != 0.0
                || block[1] != 0.0
                || block[2] != 0.0
                || block[3] != 0.0
                || block[4] != 0.0
                || block[5] != 0.0
                || block[6] != 0.0
                || block[7] != 0.0
            {
                let mv = &move_dir[c..c + 8];
                for off in 0..8 {
                    let col = c + off;
                    debug_assert_eq!(mv[off], status_move_dir(self.var_status[col]));
                    if mv[off] != 0 && block[off] != 0.0 {
                        self.row_alpha_idx.push(col);
                    }
                }
            }
            c += 8;
        }
        for col in c..n {
            debug_assert_eq!(move_dir[col], status_move_dir(self.var_status[col]));
            if move_dir[col] != 0 && alpha_vals[col] != 0.0 {
                self.row_alpha_idx.push(col);
            }
        }
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let logical = n + r;
            debug_assert_eq!(
                self.move_dir[logical],
                status_move_dir(self.var_status[logical])
            );
            if self.move_dir[logical] != 0 {
                self.row_alpha_vals[logical] = -rho_r;
                self.row_alpha_idx.push(logical);
            }
        }
    }

    pub(super) fn ftran_var_col_maybe_joint_tau(&mut self, var: usize) -> Option<usize> {
        let n = self.model.num_cols();
        let col_len = if var < n {
            let cs = self.model.col_starts();
            cs[var + 1] - cs[var]
        } else {
            1
        };
        if self
            .factor
            .prefer_joint_dense_ftran(col_len, self.rho.len())
        {
            if var < n {
                let col_starts = self.model.col_starts();
                let col_rows = self.model.col_rows();
                let col_vals = self.model.col_vals();
                self.col_entries.clear();
                for pos in col_starts[var]..col_starts[var + 1] {
                    self.col_entries.push((col_rows[pos], col_vals[pos]));
                }
                let tnnz = self.factor.ftran_col_and_tau_dense(
                    &self.col_entries,
                    &self.rho.indices,
                    &self.rho.values,
                    &mut self.alpha_q,
                    &mut self.tau_at_alpha,
                );
                return Some(tnnz);
            }
            let r = var - n;
            let col_entries = [(r, -1.0)];
            let tnnz = self.factor.ftran_col_and_tau_dense(
                &col_entries,
                &self.rho.indices,
                &self.rho.values,
                &mut self.alpha_q,
                &mut self.tau_at_alpha,
            );
            return Some(tnnz);
        }
        self.ftran_var_col(var);
        None
    }

    pub(super) fn apply_primal_dse_update(
        &mut self,
        p: usize,
        delta_xq: f64,
        inv_piv: f64,
        rho_norm_sq: f64,
        tau_aligned: bool,
    ) {
        let p_tol = self.config.primal_tol;
        if tau_aligned {
            for ((&idx, &a_i), &t_i) in self
                .alpha_q
                .indices
                .iter()
                .zip(self.alpha_q.values.iter())
                .zip(self.tau_at_alpha.iter())
            {
                if idx != p {
                    let x_new = self.x_basic[idx] - a_i * delta_xq;
                    self.x_basic[idx] = x_new;
                    let r = a_i * inv_piv;
                    self.dse_weights[idx] =
                        (self.dse_weights[idx] - 2.0 * r * t_i + r * r * rho_norm_sq).max(1e-4);
                    if !self.in_infeas[idx]
                        && (x_new < self.basic_lb[idx] - p_tol
                            || x_new > self.basic_ub[idx] + p_tol)
                    {
                        self.in_infeas[idx] = true;
                        self.infeas_rows.push(idx);
                    }
                }
            }
        } else {
            for (&i, &v) in self.tau.indices.iter().zip(self.tau.values.iter()) {
                self.tau_dense[i] = v;
            }
            for (&idx, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                if idx != p {
                    let x_new = self.x_basic[idx] - a_i * delta_xq;
                    self.x_basic[idx] = x_new;
                    let r = a_i * inv_piv;
                    self.dse_weights[idx] = (self.dse_weights[idx] - 2.0 * r * self.tau_dense[idx]
                        + r * r * rho_norm_sq)
                        .max(1e-4);
                    if !self.in_infeas[idx]
                        && (x_new < self.basic_lb[idx] - p_tol
                            || x_new > self.basic_ub[idx] + p_tol)
                    {
                        self.in_infeas[idx] = true;
                        self.infeas_rows.push(idx);
                    }
                }
            }
            for &i in &self.tau.indices {
                self.tau_dense[i] = 0.0;
            }
        }
    }
}
