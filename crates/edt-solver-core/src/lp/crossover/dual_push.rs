use crate::lp::crossover::basis_init::is_fixed_bounds;
use crate::lp::crossover::push::{
    MIN_PIVOT_ABS, MIN_PIVOT_REL, PIVOT_TOL, PushState, sparse_lookup,
};
use crate::lp::{VarStatus, VarStatusKind};

#[derive(Clone, Copy)]
enum DualDirDecision {
    ShiftOnly,
    Pivot {
        entering: usize,
        step: f64,
        alpha_pq: f64,
    },
    Skip,
}

#[derive(Clone, Copy)]
struct DualPivotStep {
    pos: usize,
    leaving: usize,
    entering: usize,
    sigma: f64,
    step: f64,
    alpha_pq: f64,
    leaving_status: VarStatus,
}

impl PushState<'_> {
    pub(super) fn run_dual_push(&mut self) {
        let mut queue: Vec<(usize, bool, f64)> = Vec::new();
        for p in 0..self.m {
            let v = self.basic_vars[p];
            let r = self.rc[v].abs();
            if r > self.dual_tol {
                let fixed_or_bound = self.is_fixed(v) || !self.is_primal_superbasic(v);
                queue.push((p, fixed_or_bound, r));
            }
        }
        queue.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });

        for (step_idx, &(pos, _, _)) in queue.iter().enumerate() {
            if step_idx % 32 == 0 && self.check_stopped() {
                return;
            }
            self.push_single_dual_superbasic(pos);
        }
    }

    fn push_single_dual_superbasic(&mut self, pos: usize) {
        for attempt in 0..2 {
            let v = self.basic_vars[pos];
            let rc_v = self.rc[v];
            if rc_v.abs() <= self.dual_tol {
                return;
            }
            let sigma = if rc_v > 0.0 { 1.0 } else { -1.0 };
            let target_lambda = rc_v.abs();
            let leave_status =
                dual_leaving_status(self.model.base_lb()[v], self.model.base_ub()[v], sigma);

            self.factor.btran_unit(pos, &mut self.rho);
            self.compute_pivot_row();
            self.charge_work((self.rho.len() + self.row_alpha_idx.len() + 16) as u64);

            match self.eval_dual_push(sigma, target_lambda, leave_status.is_some()) {
                DualDirDecision::ShiftOnly => {
                    for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                        self.y[r] += sigma * target_lambda * rho_r;
                    }
                    for &j in &self.row_alpha_idx {
                        self.rc[j] -= sigma * target_lambda * self.row_alpha_vals[j];
                    }
                    self.rc[v] = 0.0;
                    return;
                }
                DualDirDecision::Pivot {
                    entering,
                    step,
                    alpha_pq,
                } => {
                    let Some(lstat) = leave_status else {
                        return;
                    };
                    let ok = self.execute_dual_pivot(DualPivotStep {
                        pos,
                        leaving: v,
                        entering,
                        sigma,
                        step,
                        alpha_pq,
                        leaving_status: lstat,
                    });
                    if ok || attempt == 1 {
                        return;
                    }
                }
                DualDirDecision::Skip => return,
            }
        }
    }

    fn eval_dual_push(&self, sigma: f64, target_lambda: f64, can_leave: bool) -> DualDirDecision {
        let (best_sb, lambda_max, any_blocker) = self.dual_ratio_pass1(sigma, can_leave);
        if let Some((entering, alpha_pq)) = best_sb {
            return DualDirDecision::Pivot {
                entering,
                step: 0.0,
                alpha_pq,
            };
        }
        if target_lambda <= lambda_max && self.dual_shift_safe(sigma, target_lambda) {
            return DualDirDecision::ShiftOnly;
        }
        if !can_leave || !any_blocker {
            return DualDirDecision::Skip;
        }
        self.dual_ratio_pass2(sigma, target_lambda, lambda_max)
    }

    fn dual_ratio_pass1(&self, sigma: f64, can_leave: bool) -> (Option<(usize, f64)>, f64, bool) {
        let mut best_sb: Option<(usize, u8, f64, f64)> = None;
        let mut lambda_max = f64::INFINITY;
        let mut any_blocker = false;

        for &j in &self.row_alpha_idx {
            let alpha = self.row_alpha_vals[j];
            if alpha.abs() <= PIVOT_TOL {
                continue;
            }
            let st = self.var_status[j];
            let rc_j = self.rc[j];
            let sb_tier = if st == VarStatus::ZERO {
                2u8
            } else {
                u8::from(rc_j.abs() <= self.dual_tol && self.is_primal_superbasic(j))
            };
            if sb_tier > 0 && can_leave && alpha.abs() >= MIN_PIVOT_ABS {
                let better = best_sb.is_none_or(|(bj, bt, ba, _)| {
                    sb_tier > bt
                        || (sb_tier == bt
                            && (alpha.abs() > ba
                                || (alpha.abs().to_bits() == ba.to_bits() && j < bj)))
                });
                if better {
                    best_sb = Some((j, sb_tier, alpha.abs(), alpha));
                }
                continue;
            }

            let g = -sigma * alpha;
            let harris = match st.kind() {
                VarStatusKind::AtLower if g < -PIVOT_TOL => (rc_j.max(0.0) + self.dual_tol) / (-g),
                VarStatusKind::AtUpper if g > PIVOT_TOL => ((-rc_j).max(0.0) + self.dual_tol) / g,
                _ => continue,
            };
            any_blocker = true;
            if harris < lambda_max {
                lambda_max = harris;
            }
        }
        (best_sb.map(|(j, _, _, a)| (j, a)), lambda_max, any_blocker)
    }

    fn dual_ratio_pass2(&self, sigma: f64, target_lambda: f64, lambda_max: f64) -> DualDirDecision {
        let row_max_alpha = self
            .row_alpha_idx
            .iter()
            .fold(0.0_f64, |acc, &j| acc.max(self.row_alpha_vals[j].abs()));
        let piv_floor = (MIN_PIVOT_REL * row_max_alpha).max(MIN_PIVOT_ABS);
        let mut best_q: Option<(usize, f64, f64, f64)> = None;
        for &j in &self.row_alpha_idx {
            let alpha = self.row_alpha_vals[j];
            if alpha.abs() < piv_floor {
                continue;
            }
            let g = -sigma * alpha;
            let rc_j = self.rc[j];
            let ratio = match self.var_status[j].kind() {
                VarStatusKind::AtLower if g < -PIVOT_TOL => rc_j.max(0.0) / (-g),
                VarStatusKind::AtUpper if g > PIVOT_TOL => (-rc_j).max(0.0) / g,
                _ => continue,
            };
            if ratio <= lambda_max {
                let better = best_q.is_none_or(|(bj, _, ba, _)| {
                    alpha.abs() > ba || (alpha.abs().to_bits() == ba.to_bits() && j < bj)
                });
                if better {
                    best_q = Some((j, ratio, alpha.abs(), alpha));
                }
            }
        }

        match best_q {
            Some((entering, ratio, _, alpha_pq)) => DualDirDecision::Pivot {
                entering,
                step: ratio.clamp(0.0, target_lambda),
                alpha_pq,
            },
            None => DualDirDecision::Skip,
        }
    }

    fn dual_shift_safe(&self, sigma: f64, step: f64) -> bool {
        let tol = 2.0 * self.dual_tol;
        for &j in &self.row_alpha_idx {
            let alpha = self.row_alpha_vals[j];
            if alpha.abs() <= PIVOT_TOL {
                continue;
            }
            let next_rc = self.rc[j] - sigma * step * alpha;
            let ok = match self.var_status[j].kind() {
                VarStatusKind::AtLower => next_rc >= -tol,
                VarStatusKind::AtUpper => next_rc <= tol,
                VarStatusKind::Zero => next_rc.abs() <= tol,
                VarStatusKind::Basic(_) | VarStatusKind::Fixed => true,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn execute_dual_pivot(&mut self, pv: DualPivotStep) -> bool {
        self.fill_col_entries(pv.entering);
        self.factor
            .ftran_sparse_save_spike(&self.col_buf, &mut self.alpha_q);
        self.charge_work((self.col_buf.len() + self.alpha_q.len() + 16) as u64);

        let pivot_alpha = sparse_lookup(&self.alpha_q, pv.pos);
        let scale = 1.0_f64.max(pivot_alpha.abs()).max(pv.alpha_pq.abs());
        if pivot_alpha.abs() < MIN_PIVOT_ABS || (pivot_alpha - pv.alpha_pq).abs() > 1e-3 * scale {
            if self.factor.num_etas() > 0 {
                self.factorize_and_repair_singular();
                return false;
            }
            return true;
        }

        if pv.step > 0.0 {
            for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                self.y[r] += pv.sigma * pv.step * rho_r;
            }
            for &j in &self.row_alpha_idx {
                self.rc[j] -= pv.sigma * pv.step * self.row_alpha_vals[j];
            }
            self.rc[pv.leaving] -= pv.sigma * pv.step;
        }
        self.rc[pv.entering] = 0.0;

        self.basic_vars[pv.pos] = pv.entering;
        self.var_status[pv.entering] = VarStatus::basic(pv.pos);
        self.var_status[pv.leaving] = pv.leaving_status;

        let ok = self.factor.update_forrest_tomlin(pv.pos, pivot_alpha);
        if !ok || self.factor.needs_refactor(self.refactor_freq) {
            self.factorize_and_repair_singular();
        }
        true
    }
}

fn dual_leaving_status(lb: f64, ub: f64, sigma: f64) -> Option<VarStatus> {
    if is_fixed_bounds(lb, ub) {
        Some(VarStatus::FIXED)
    } else if sigma > 0.0 {
        lb.is_finite().then_some(VarStatus::AT_LOWER)
    } else {
        ub.is_finite().then_some(VarStatus::AT_UPPER)
    }
}
