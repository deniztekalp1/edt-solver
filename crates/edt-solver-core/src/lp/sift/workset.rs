use crate::lp::dual_feas::carried_nonbasic_status;
use crate::lp::dual_simplex::{DualSimplexSolver, PIVOT_TOL};
use crate::lp::ratio_test::MoveDir;
use crate::lp::{VarStatus, VarStatusKind};

use super::FIXED_BOUND_TOL;

pub(super) enum ExcludedDualPricing {
    CertifiedAndSynced,
    Violators(Vec<(usize, f64, f64)>),
}

impl DualSimplexSolver {
    pub(super) fn sift_init_or_refresh(&mut self, is_warm: bool) {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let init_cap = m.saturating_mul(3).clamp(1_024, (n / 4).max(1_024));
        let max_cap = m.saturating_mul(10).clamp(4_096, (n / 2).max(4_096));

        let need_fresh = self.sift.work_cols.is_empty() || self.sift.in_work.len() != n;
        if need_fresh {
            self.sift_build_initial_working_set(is_warm, init_cap);
        } else {
            let mut added_basic = false;
            for &v in &self.basic_vars {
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
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        self.sift.in_work.clear();
        self.sift.in_work.resize(n, false);
        self.sift.work_cols.clear();

        for &v in &self.basic_vars {
            if v < n && !self.sift.in_work[v] {
                self.sift.in_work[v] = true;
                self.sift.work_cols.push(v);
            }
        }

        let row_starts = self.model.row_starts();
        let row_cols = self.model.row_cols();
        for r in 0..m {
            let mut best = [(usize::MAX, f64::INFINITY); 3];
            for &c_u32 in &row_cols[row_starts[r]..row_starts[r + 1]] {
                let j = c_u32 as usize;
                if !self.move_dir[j].is_active() {
                    continue;
                }
                let sc = self.sift_init_col_score(j, is_warm);
                if sc
                    .total_cmp(&best[2].1)
                    .then_with(|| j.cmp(&best[2].0))
                    .is_lt()
                {
                    best[2] = (j, sc);
                    if best[2]
                        .1
                        .total_cmp(&best[1].1)
                        .then_with(|| best[2].0.cmp(&best[1].0))
                        .is_lt()
                    {
                        best.swap(1, 2);
                    }
                    if best[1]
                        .1
                        .total_cmp(&best[0].1)
                        .then_with(|| best[1].0.cmp(&best[0].0))
                        .is_lt()
                    {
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
                if !self.sift.in_work[j] && self.move_dir[j].is_active() {
                    score_buf.push((j, self.sift_init_col_score(j, is_warm)));
                }
            }
            if score_buf.len() > need {
                score_buf.select_nth_unstable_by(need, |a, b| {
                    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
                });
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
        let d = self.reduced_costs[j];
        let raw = match self.var_status[j].kind() {
            VarStatusKind::AtLower => d,
            VarStatusKind::AtUpper => -d,
            VarStatusKind::Zero => -d.abs(),
            VarStatusKind::Basic(_) | VarStatusKind::Fixed => return f64::INFINITY,
        };
        if !is_warm && raw > 0.0 {
            let cs = self.model.col_starts();
            let col_nnz = (cs[j + 1] - cs[j]).max(1) as f64;
            raw / col_nnz
        } else {
            raw
        }
    }

    pub(super) fn sift_rebuild_csr(&mut self) {
        let m = self.model.num_rows();
        let wn = self.sift.work_cols.len();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();

        self.sift.row_starts.clear();
        self.sift.row_starts.resize(m + 1, 0);
        let mut nnz = 0usize;
        for &j in &self.sift.work_cols {
            let s = col_starts[j];
            let e = col_starts[j + 1];
            nnz += e - s;
            for &r in &col_rows[s..e] {
                self.sift.row_starts[r + 1] += 1;
            }
        }
        for r in 0..m {
            self.sift.row_starts[r + 1] += self.sift.row_starts[r];
        }

        self.sift.row_cols.resize(nnz, 0);
        self.sift.row_vals.resize(nnz, 0.0);
        let mut cursor = self.sift.row_starts[..m].to_vec();
        for (k, &j) in self.sift.work_cols.iter().enumerate() {
            let k_u32 = k as u32;
            for pos in col_starts[j]..col_starts[j + 1] {
                let r = col_rows[pos];
                let dst = cursor[r];
                self.sift.row_cols[dst] = k_u32;
                self.sift.row_vals[dst] = col_vals[pos];
                cursor[r] += 1;
            }
        }
        if self.sift.alpha_work.len() < wn {
            self.sift.alpha_work.resize(wn, 0.0);
        }
    }

    pub(super) fn sift_recompute_excluded_contrib(&mut self) {
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();

        self.sift.excluded_rhs.resize(m, 0.0);
        self.sift.excluded_rhs.fill(0.0);
        let mut ex_obj = 0.0_f64;

        for j in 0..n {
            if self.sift.in_work[j] {
                continue;
            }
            debug_assert!(!self.var_status[j].is_basic());
            let xj = self.nonbasic_val(j);
            if xj == 0.0 {
                continue;
            }
            let cj = self.cost[j];
            if cj != 0.0 {
                ex_obj += cj * xj;
            }
            for pos in col_starts[j]..col_starts[j + 1] {
                self.sift.excluded_rhs[col_rows[pos]] -= col_vals[pos] * xj;
            }
        }
        self.sift.excluded_obj = ex_obj;
    }

    pub(super) fn sift_prune_working_set(&mut self, target_cap: usize, protect: &[usize]) {
        if self.sift.work_cols.len() <= target_cap {
            return;
        }
        let mut score_buf = std::mem::take(&mut self.sift.score_buf);
        score_buf.clear();
        let mut keep = Vec::with_capacity(self.sift.work_cols.len());

        for &j in &self.sift.work_cols {
            if self.var_status[j].is_basic() || protect.binary_search(&j).is_ok() {
                keep.push(j);
            } else {
                let d = self.reduced_costs[j];
                let slack = match self.var_status[j].kind() {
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
            score_buf.select_nth_unstable_by(rem, |a, b| {
                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            });
            for &(j, _) in &score_buf[rem..] {
                self.sift.in_work[j] = false;
            }
            for &(j, _) in &score_buf[..rem] {
                keep.push(j);
            }
        } else {
            for &(j, _) in &score_buf {
                keep.push(j);
            }
        }
        keep.sort_unstable();
        self.sift.work_cols = keep;
        self.sift.score_buf = score_buf;
        self.sift_rebuild_csr();
    }

    pub(super) fn sift_add_columns(&mut self, chosen: &[(usize, f64, f64)], flip_bounded: bool) {
        let total = self.model.num_total();
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let max_cap = m.saturating_mul(10).clamp(4_096, (n / 2).max(4_096));

        let mut added = Vec::with_capacity(chosen.len());
        for &(j, dj, _) in chosen {
            self.reduced_costs[j] = dj;
            if flip_bounded {
                self.sift_flip_if_bounded_violator(j, dj);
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
            let target = (max_cap * 3) / 4;
            self.sift_prune_working_set(target, &added);
        } else {
            self.sift_rebuild_csr();
        }
        self.sift_recompute_excluded_contrib();
        self.sift.devex.register_added_cols(&added, total);
    }

    #[inline]
    fn sift_flip_if_bounded_violator(&mut self, j: usize, dj: f64) {
        let d_tol = self.dual_tol();
        match self.var_status[j] {
            VarStatus::AT_LOWER
                if dj < -d_tol
                    && self.ub[j].is_finite()
                    && (self.ub[j] - self.lb[j]).abs() > FIXED_BOUND_TOL =>
            {
                self.set_var_status(j, VarStatus::AT_UPPER);
            }
            VarStatus::AT_UPPER
                if dj > d_tol
                    && self.lb[j].is_finite()
                    && (self.ub[j] - self.lb[j]).abs() > FIXED_BOUND_TOL =>
            {
                self.set_var_status(j, VarStatus::AT_LOWER);
            }
            _ => {}
        }
    }

    pub(super) fn sift_price_excluded_duals(&mut self) -> ExcludedDualPricing {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let d_tol = self.dual_tol();

        let row_starts = self.model.row_starts();
        let row_cols = self.model.row_cols();
        let row_vals = self.model.row_vals();
        let mut active_nnz = 0usize;
        for r in 0..m {
            if self.dual_y[r] != 0.0 {
                active_nnz += row_starts[r + 1] - row_starts[r];
            }
        }
        let total_nnz = self.model.nnz();
        let use_csr = active_nnz.saturating_mul(2) < total_nnz;

        self.sift.full_dot.resize(n, 0.0);
        if use_csr {
            self.sift.full_dot.fill(0.0);
            for r in 0..m {
                let yr = self.dual_y[r];
                if yr == 0.0 {
                    continue;
                }
                let s = row_starts[r];
                let e = row_starts[r + 1];
                for (&c_u32, &val) in row_cols[s..e].iter().zip(&row_vals[s..e]) {
                    self.sift.full_dot[c_u32 as usize] += yr * val;
                }
            }
        } else {
            let col_starts = self.model.col_starts();
            let col_rows = self.model.col_rows();
            let col_vals = self.model.col_vals();
            for j in 0..n {
                if self.sift.in_work[j] {
                    continue;
                }
                let mut dot = 0.0_f64;
                for pos in col_starts[j]..col_starts[j + 1] {
                    dot += col_vals[pos] * self.dual_y[col_rows[pos]];
                }
                self.sift.full_dot[j] = dot;
            }
        }

        let mut violators = Vec::new();
        for j in 0..n {
            if self.sift.in_work[j] {
                continue;
            }
            let dj = self.cost[j] - self.sift.full_dot[j];
            let viol = match self.var_status[j].kind() {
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
                    self.reduced_costs[j] = self.cost[j] - self.sift.full_dot[j];
                }
            }
            return ExcludedDualPricing::CertifiedAndSynced;
        }
        ExcludedDualPricing::Violators(violators)
    }

    pub(super) fn sift_price_excluded_farkas(
        &mut self,
        leaving_sign: f64,
    ) -> Vec<(usize, f64, f64)> {
        let n = self.model.num_cols();
        let row_starts = self.model.row_starts();
        let row_cols = self.model.row_cols();
        let row_vals = self.model.row_vals();

        self.sift.full_dot.resize(n, 0.0);
        self.sift.full_dot.fill(0.0);
        let mut work = 0usize;
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let s = row_starts[r];
            let e = row_starts[r + 1];
            work += e - s;
            for (&c_u32, &val) in row_cols[s..e].iter().zip(&row_vals[s..e]) {
                self.sift.full_dot[c_u32 as usize] += rho_r * val;
            }
        }
        crate::work::add((n + work) as u64);

        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();

        let mut breakers = Vec::new();
        for j in 0..n {
            if self.sift.in_work[j] || !self.move_dir[j].is_active() {
                continue;
            }
            let mv = self.move_dir[j];
            let a = self.sift.full_dot[j];
            let aa = if mv.is_free() {
                a.abs()
            } else {
                (leaving_sign * f64::from(mv.code())) * a
            };
            if aa > PIVOT_TOL {
                let mut dot_y = 0.0_f64;
                for pos in col_starts[j]..col_starts[j + 1] {
                    dot_y += col_vals[pos] * self.dual_y[col_rows[pos]];
                }
                let dj = self.cost[j] - dot_y;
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
        let n = self.model.num_cols();
        let wn = self.sift.work_cols.len();
        let mut est_work = 0usize;
        for &r in &self.rho.indices {
            est_work += self.sift.row_starts[r + 1] - self.sift.row_starts[r];
        }

        if wn > 0 && est_work.saturating_mul(3) >= wn {
            self.compute_pivot_row_sifted_dense(wn);
        } else {
            self.compute_pivot_row_sifted_sparse();
        }

        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let logical = n + r;
            if self.move_dir[logical].is_active() {
                self.row_alpha_vals[logical] = -rho_r;
                self.row_alpha_idx.push(logical);
            }
        }
    }

    fn compute_pivot_row_sifted_dense(&mut self, wn: usize) {
        self.solve_telemetry.pricing_dense_pivots =
            self.solve_telemetry.pricing_dense_pivots.saturating_add(1);
        let row_starts = &self.sift.row_starts;
        let row_cols = &self.sift.row_cols;
        let row_vals = &self.sift.row_vals;
        let alpha_w = &mut self.sift.alpha_work[..wn];
        alpha_w.fill(0.0);
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let start = row_starts[r];
            let end = row_starts[r + 1];
            for (&k_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                alpha_w[k_u32 as usize] += rho_r * val;
            }
        }
        let work_cols = &self.sift.work_cols;
        let move_dir = &self.move_dir;
        let row_alpha_vals = &mut self.row_alpha_vals;
        let mut k = 0usize;
        while k + 8 <= wn {
            let blk = &alpha_w[k..k + 8];
            if blk[0] != 0.0
                || blk[1] != 0.0
                || blk[2] != 0.0
                || blk[3] != 0.0
                || blk[4] != 0.0
                || blk[5] != 0.0
                || blk[6] != 0.0
                || blk[7] != 0.0
            {
                for off in 0..8 {
                    let v = blk[off];
                    if v != 0.0 {
                        let c = work_cols[k + off];
                        if move_dir[c].is_active() {
                            row_alpha_vals[c] = v;
                            self.row_alpha_idx.push(c);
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
                    self.row_alpha_idx.push(c);
                }
            }
        }
    }

    fn compute_pivot_row_sifted_sparse(&mut self) {
        self.solve_telemetry.pricing_sparse_pivots =
            self.solve_telemetry.pricing_sparse_pivots.saturating_add(1);
        self.row_alpha_stamp = self.row_alpha_stamp.wrapping_add(1);
        if self.row_alpha_stamp == 0 {
            self.row_alpha_mark.fill(0);
            self.row_alpha_stamp = 1;
        }
        let stamp = self.row_alpha_stamp;
        let row_starts = &self.sift.row_starts;
        let row_cols = &self.sift.row_cols;
        let row_vals = &self.sift.row_vals;
        let work_cols = &self.sift.work_cols;
        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let start = row_starts[r];
            let end = row_starts[r + 1];
            for (&k_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                let c = work_cols[k_u32 as usize];
                if !self.move_dir[c].is_active() {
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
        }
    }

    pub(in crate::lp) fn sift_align_nonbasic_statuses(&mut self) {
        let dual_tol = self.dual_tol();
        let n = self.model.num_cols();
        let total = self.model.num_total();
        for i in 0..self.sift.work_cols.len() {
            align_single_var(self, self.sift.work_cols[i], dual_tol);
        }
        for v in n..total {
            align_single_var(self, v, dual_tol);
        }
    }

    pub(in crate::lp) fn sift_apply_cost_perturbation(&mut self, base_mag: f64) {
        let n = self.model.num_cols();
        let total = self.model.num_total();
        for i in 0..self.sift.work_cols.len() {
            perturb_single_var(self, self.sift.work_cols[i], base_mag);
        }
        for v in n..total {
            perturb_single_var(self, v, base_mag);
        }
    }
}

#[inline]
fn align_single_var(solver: &mut DualSimplexSolver, v: usize, dual_tol: f64) {
    if solver.var_status[v].is_basic() {
        solver.move_dir[v] = MoveDir::Blocked;
        return;
    }
    let st = carried_nonbasic_status(
        solver.lb[v],
        solver.ub[v],
        solver.reduced_costs[v],
        dual_tol,
        solver.var_status[v],
    );
    solver.set_var_status(v, st);
}

#[inline]
fn perturb_single_var(solver: &mut DualSimplexSolver, v: usize, base_mag: f64) {
    let shift = match solver.var_status[v].kind() {
        VarStatusKind::AtLower => base_mag * (0.25 + solver.next_rand_unit()),
        VarStatusKind::AtUpper => -base_mag * (0.25 + solver.next_rand_unit()),
        VarStatusKind::Basic(_) | VarStatusKind::Fixed | VarStatusKind::Zero => 0.0,
    };
    if shift != 0.0 {
        solver.cost[v] += shift;
        solver.reduced_costs[v] += shift;
    }
}
