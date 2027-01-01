use crate::lp::VarStatus;
use crate::lp::crossover::basis_init::is_fixed_bounds;
use crate::lp::crossover::push::{MIN_PIVOT_ABS, MIN_PIVOT_REL, PIVOT_TOL, PRIMAL_TOL, PushState};

#[derive(Clone, Copy)]
enum PrimalDirOutcome {
    BoundHit {
        theta: f64,
        target_status: VarStatus,
        target_val: f64,
    },
    BasisPivot {
        theta: f64,
        leave_pos: usize,
        leave_status: VarStatus,
        leave_val: f64,
        pivot_alpha: f64,
        leave_is_fixed: bool,
    },
    Unbounded,
    Unstable,
}

impl PushState<'_> {
    pub(super) fn run_primal_push(&mut self) {
        let mut superbasics = self.collect_primal_superbasics();
        self.recompute_primal();

        superbasics.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| {
                    if a.1 {
                        b.2.total_cmp(&a.2)
                    } else {
                        a.2.total_cmp(&b.2)
                    }
                })
                .then_with(|| a.0.cmp(&b.0))
        });

        for (step_idx, &(q, _, _)) in superbasics.iter().enumerate() {
            if step_idx % 32 == 0 && self.check_stopped() {
                return;
            }
            if !self.var_status[q].is_basic() {
                self.push_single_primal_superbasic(q);
            }
        }
    }

    fn collect_primal_superbasics(&mut self) -> Vec<(usize, bool, f64)> {
        let lb = self.model.base_lb();
        let ub = self.model.base_ub();
        let mut superbasics = Vec::new();

        for v in 0..self.total {
            if self.var_status[v].is_basic() {
                continue;
            }
            if is_fixed_bounds(lb[v], ub[v]) {
                self.x[v] = lb[v];
                self.var_status[v] = VarStatus::FIXED;
                continue;
            }
            if !lb[v].is_finite() && !ub[v].is_finite() {
                self.var_status[v] = VarStatus::ZERO;
                if self.x[v].abs() > self.sb_tol_for(v) {
                    superbasics.push((v, true, f64::INFINITY));
                } else {
                    self.x[v] = 0.0;
                }
                continue;
            }
            self.classify_bounded_nonbasic(v, lb[v], ub[v], &mut superbasics);
        }
        superbasics
    }

    fn classify_bounded_nonbasic(
        &mut self,
        v: usize,
        lb_v: f64,
        ub_v: f64,
        superbasics: &mut Vec<(usize, bool, f64)>,
    ) {
        let tol = self.sb_tol_for(v);
        let snap_tol = 1e-9;
        let rc_v = self.rc[v];
        if rc_v > self.dual_tol && lb_v.is_finite() {
            if self.x[v] > lb_v + tol {
                superbasics.push((v, true, rc_v));
            } else {
                if (self.x[v] - lb_v).abs() <= snap_tol {
                    self.x[v] = lb_v;
                }
                self.var_status[v] = VarStatus::AT_LOWER;
            }
            return;
        }
        if rc_v < -self.dual_tol && ub_v.is_finite() {
            if self.x[v] < ub_v - tol {
                superbasics.push((v, true, -rc_v));
            } else {
                if (ub_v - self.x[v]).abs() <= snap_tol {
                    self.x[v] = ub_v;
                }
                self.var_status[v] = VarStatus::AT_UPPER;
            }
            return;
        }
        let d_lo = if lb_v.is_finite() {
            (self.x[v] - lb_v).max(0.0)
        } else {
            f64::INFINITY
        };
        let d_hi = if ub_v.is_finite() {
            (ub_v - self.x[v]).max(0.0)
        } else {
            f64::INFINITY
        };
        let d_min = d_lo.min(d_hi);
        if d_min <= tol {
            if d_lo <= d_hi && lb_v.is_finite() {
                if d_lo <= snap_tol {
                    self.x[v] = lb_v;
                }
                self.var_status[v] = VarStatus::AT_LOWER;
            } else if ub_v.is_finite() {
                if d_hi <= snap_tol {
                    self.x[v] = ub_v;
                }
                self.var_status[v] = VarStatus::AT_UPPER;
            }
        } else {
            superbasics.push((v, false, d_min));
        }
    }

    fn push_single_primal_superbasic(&mut self, q: usize) {
        let rc_q = self.rc[q];
        let lb_q = self.model.base_lb()[q];
        let ub_q = self.model.base_ub()[q];
        let tol = self.sb_tol_for(q);
        if rc_q.abs() <= self.dual_tol
            && ((lb_q.is_finite() && (self.x[q] - lb_q).abs() <= tol)
                || (ub_q.is_finite() && (ub_q - self.x[q]).abs() <= tol))
        {
            return;
        }

        let allow_down = rc_q >= -self.dual_tol;
        let allow_up = rc_q <= self.dual_tol;

        for attempt in 0..2 {
            self.fill_col_entries(q);
            self.factor
                .ftran_sparse_save_spike(&self.col_buf, &mut self.alpha_q);
            self.charge_work((self.col_buf.len() + self.alpha_q.len() + 16) as u64);

            let down = if allow_down {
                self.eval_primal_dir(q, -1.0)
            } else {
                PrimalDirOutcome::Unbounded
            };
            let up = if allow_up {
                self.eval_primal_dir(q, 1.0)
            } else {
                PrimalDirOutcome::Unbounded
            };

            match pick_primal_direction(down, up) {
                Some((sigma, outcome)) => {
                    self.apply_primal_outcome(q, sigma, outcome);
                    return;
                }
                None => {
                    if attempt == 0 && self.factor.num_etas() > 0 {
                        self.factorize_and_repair_singular();
                        self.recompute_primal();
                    } else {
                        return;
                    }
                }
            }
        }
    }

    fn eval_primal_dir(&self, q: usize, sigma: f64) -> PrimalDirOutcome {
        let lb = self.model.base_lb();
        let ub = self.model.base_ub();
        let (theta_q, target_status, target_val) = if sigma < 0.0 {
            if lb[q].is_finite() {
                ((self.x[q] - lb[q]).max(0.0), VarStatus::AT_LOWER, lb[q])
            } else {
                (f64::INFINITY, VarStatus::ZERO, 0.0)
            }
        } else if ub[q].is_finite() {
            ((ub[q] - self.x[q]).max(0.0), VarStatus::AT_UPPER, ub[q])
        } else {
            (f64::INFINITY, VarStatus::ZERO, 0.0)
        };

        let (theta_max, any_blocker) = self.primal_ratio_pass1(sigma);
        if theta_q.is_finite() && theta_q <= theta_max && self.primal_step_safe(sigma, theta_q) {
            return PrimalDirOutcome::BoundHit {
                theta: theta_q,
                target_status,
                target_val,
            };
        }
        if !any_blocker {
            return PrimalDirOutcome::Unbounded;
        }
        self.primal_ratio_pass2(sigma, theta_q, theta_max)
    }

    fn primal_ratio_pass1(&self, sigma: f64) -> (f64, bool) {
        let lb = self.model.base_lb();
        let ub = self.model.base_ub();
        let mut theta_max = f64::INFINITY;
        let mut any_blocker = false;

        for (&p, &alpha_p) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            if alpha_p.abs() <= PIVOT_TOL {
                continue;
            }
            let g_p = -sigma * alpha_p;
            let bv = self.basic_vars[p];
            let tol = if is_fixed_bounds(lb[bv], ub[bv]) {
                0.0
            } else {
                PRIMAL_TOL
            };
            let harris = if g_p > PIVOT_TOL && ub[bv].is_finite() {
                ((ub[bv] - self.x[bv]).max(0.0) + tol) / g_p
            } else if g_p < -PIVOT_TOL && lb[bv].is_finite() {
                ((self.x[bv] - lb[bv]).max(0.0) + tol) / (-g_p)
            } else {
                continue;
            };
            any_blocker = true;
            if harris < theta_max {
                theta_max = harris;
            }
        }
        (theta_max, any_blocker)
    }

    fn primal_ratio_pass2(&self, sigma: f64, theta_q: f64, theta_max: f64) -> PrimalDirOutcome {
        let lb = self.model.base_lb();
        let ub = self.model.base_ub();
        let ratio_cap = theta_max.min(theta_q);
        let col_max_alpha = self
            .alpha_q
            .values
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let piv_floor = (MIN_PIVOT_REL * col_max_alpha).max(MIN_PIVOT_ABS);
        let mut max_alpha = 0.0_f64;

        for (&p, &alpha_p) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            if alpha_p.abs() < piv_floor {
                continue;
            }
            let g_p = -sigma * alpha_p;
            let bv = self.basic_vars[p];
            let ratio = if g_p > PIVOT_TOL && ub[bv].is_finite() {
                (ub[bv] - self.x[bv]).max(0.0) / g_p
            } else if g_p < -PIVOT_TOL && lb[bv].is_finite() {
                (self.x[bv] - lb[bv]).max(0.0) / (-g_p)
            } else {
                continue;
            };
            if ratio <= ratio_cap {
                max_alpha = max_alpha.max(alpha_p.abs());
            }
        }
        if max_alpha < piv_floor {
            return PrimalDirOutcome::Unstable;
        }

        let prefer_floor = (1e-2 * max_alpha).max(piv_floor);
        let mut best: Option<(usize, u8, f64, f64, VarStatus, f64, f64)> = None;
        for (&p, &alpha_p) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            if alpha_p.abs() < piv_floor {
                continue;
            }
            let g_p = -sigma * alpha_p;
            let bv = self.basic_vars[p];
            let fixed = is_fixed_bounds(lb[bv], ub[bv]);
            let (ratio, lstat, lval) = if g_p > PIVOT_TOL && ub[bv].is_finite() {
                let st = if fixed {
                    VarStatus::FIXED
                } else {
                    VarStatus::AT_UPPER
                };
                ((ub[bv] - self.x[bv]).max(0.0) / g_p, st, ub[bv])
            } else if g_p < -PIVOT_TOL && lb[bv].is_finite() {
                let st = if fixed {
                    VarStatus::FIXED
                } else {
                    VarStatus::AT_LOWER
                };
                ((self.x[bv] - lb[bv]).max(0.0) / (-g_p), st, lb[bv])
            } else {
                continue;
            };
            if ratio > ratio_cap {
                continue;
            }
            let tier = if alpha_p.abs() >= prefer_floor {
                if fixed {
                    2u8
                } else {
                    u8::from(self.rc[bv].abs() > self.dual_tol)
                }
            } else {
                0u8
            };
            let better = best.is_none_or(|(bp, bt, _, ba, _, _, _)| {
                tier > bt
                    || (tier == bt
                        && (alpha_p.abs() > ba
                            || (alpha_p.abs().to_bits() == ba.to_bits() && p < bp)))
            });
            if better {
                best = Some((p, tier, ratio, alpha_p.abs(), lstat, lval, alpha_p));
            }
        }

        match best {
            Some((leave_pos, tier, ratio, _, leave_status, leave_val, pivot_alpha)) => {
                PrimalDirOutcome::BasisPivot {
                    theta: ratio.clamp(0.0, theta_q),
                    leave_pos,
                    leave_status,
                    leave_val,
                    pivot_alpha,
                    leave_is_fixed: tier > 0,
                }
            }
            None => PrimalDirOutcome::Unstable,
        }
    }

    fn primal_step_safe(&self, sigma: f64, theta: f64) -> bool {
        let lb = self.model.base_lb();
        let ub = self.model.base_ub();
        let tol = 2.0 * PRIMAL_TOL;
        for (&p, &alpha_p) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            if alpha_p.abs() <= PIVOT_TOL {
                continue;
            }
            let bv = self.basic_vars[p];
            let cur_x = self.x[bv];
            let next_x = cur_x - sigma * theta * alpha_p;
            let cur_viol = (lb[bv] - cur_x).max(cur_x - ub[bv]).max(0.0);
            let next_viol = (lb[bv] - next_x).max(next_x - ub[bv]).max(0.0);
            if next_viol > cur_viol + tol {
                return false;
            }
        }
        true
    }

    fn apply_primal_outcome(&mut self, q: usize, sigma: f64, outcome: PrimalDirOutcome) {
        match outcome {
            PrimalDirOutcome::BoundHit {
                theta,
                target_status,
                target_val,
            } => {
                for (&p, &alpha_p) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                    self.x[self.basic_vars[p]] -= sigma * theta * alpha_p;
                }
                self.x[q] = target_val;
                self.var_status[q] = target_status;
                #[cfg(test)]
                {
                    self.primal_pushes += 1;
                }
            }
            PrimalDirOutcome::BasisPivot {
                theta,
                leave_pos,
                leave_status,
                leave_val,
                pivot_alpha,
                ..
            } => {
                let leaving = self.basic_vars[leave_pos];
                for (&p, &alpha_p) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                    self.x[self.basic_vars[p]] -= sigma * theta * alpha_p;
                }
                self.x[q] += sigma * theta;
                if (self.x[leaving] - leave_val).abs() <= 1e-4 * (1.0 + leave_val.abs()) {
                    self.x[leaving] = leave_val;
                }

                self.basic_vars[leave_pos] = q;
                self.var_status[q] = VarStatus::basic(leave_pos);
                self.var_status[leaving] = leave_status;

                let ok = self.factor.update_forrest_tomlin(leave_pos, pivot_alpha);
                if !ok || self.factor.needs_refactor(self.refactor_freq) {
                    self.factorize_and_repair_singular();
                    self.recompute_primal();
                }
                #[cfg(test)]
                {
                    self.primal_pivots += 1;
                }
            }
            PrimalDirOutcome::Unbounded | PrimalDirOutcome::Unstable => {}
        }
    }
}

fn pick_primal_direction(
    down: PrimalDirOutcome,
    up: PrimalDirOutcome,
) -> Option<(f64, PrimalDirOutcome)> {
    match (down, up) {
        (
            d @ PrimalDirOutcome::BoundHit { theta: td, .. },
            u @ PrimalDirOutcome::BoundHit { theta: tu, .. },
        ) => {
            if td <= tu {
                Some((-1.0, d))
            } else {
                Some((1.0, u))
            }
        }
        (d @ PrimalDirOutcome::BoundHit { .. }, _) => Some((-1.0, d)),
        (_, u @ PrimalDirOutcome::BoundHit { .. }) => Some((1.0, u)),
        (
            d @ PrimalDirOutcome::BasisPivot {
                pivot_alpha: ad,
                leave_is_fixed: fd,
                ..
            },
            u @ PrimalDirOutcome::BasisPivot {
                pivot_alpha: au,
                leave_is_fixed: fu,
                ..
            },
        ) => {
            if (fd && !fu) || (fd == fu && ad.abs() >= au.abs()) {
                Some((-1.0, d))
            } else {
                Some((1.0, u))
            }
        }
        (d @ PrimalDirOutcome::BasisPivot { .. }, _) => Some((-1.0, d)),
        (_, u @ PrimalDirOutcome::BasisPivot { .. }) => Some((1.0, u)),
        _ => None,
    }
}
