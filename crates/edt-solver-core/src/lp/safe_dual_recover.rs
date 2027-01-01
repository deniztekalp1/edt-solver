//! Zero-allocation dual-certificate recovery (free-variable refinement, BTRAN shift,
//! and radial scaling) for Neumaier-Shcherbina safe dual bounding.

use super::{
    RecoverBasis, SafeDualEvalRequest, SafeDualInput, SafeDualScratch, clamp_row_dual,
    compute_reduced_cost_interval, compute_reduced_cost_interval_fast,
    eval_unscaled_safe_dual_into, term_bound_down,
};

struct RecoverCtx<'a> {
    input: &'a SafeDualInput<'a>,
    basis: &'a RecoverBasis<'a>,
    unbounded: &'a [usize],
    need_rc: bool,
}

impl RecoverCtx<'_> {
    #[inline]
    fn col_base_rc(&self, j: usize) -> f64 {
        if let Some(rc) = self.basis.base_rc {
            return rc[j];
        }
        let (s, e) = (self.input.csc.starts[j], self.input.csc.starts[j + 1]);
        let mut sum = self.input.obj[j];
        for p in s..e {
            let y = self.basis.base_duals[self.input.csc.rows[p]];
            if y != 0.0 {
                sum -= self.input.csc.vals[p] * y;
            }
        }
        sum
    }

    fn precheck(&self, shifted_duals: &[f64]) -> bool {
        let mut work = shifted_duals.len() as u64;
        let rows_ok = shifted_duals.iter().enumerate().all(|(r, &y)| {
            y.is_finite()
                && (y == 0.0
                    || term_bound_down(y, self.input.row_lhs[r], self.input.row_rhs[r]).is_some())
        });
        if !rows_ok {
            crate::work::add(work.max(1));
            return false;
        }
        for &j in self.unbounded {
            let (s, e) = (self.input.csc.starts[j], self.input.csc.starts[j + 1]);
            work = work.saturating_add((e - s) as u64 + 1);
            let (lb, ub) = (self.input.col_lb[j], self.input.col_ub[j]);
            let ok = |iv: Option<(f64, f64, f64)>| {
                iv.is_some_and(|(_, lo, hi)| {
                    term_bound_down(lo, lb, ub).is_some() && term_bound_down(hi, lb, ub).is_some()
                })
            };
            let (rows, vals) = (&self.input.csc.rows[s..e], &self.input.csc.vals[s..e]);
            let fast =
                compute_reduced_cost_interval_fast(self.input.obj[j], rows, vals, shifted_duals);
            if ok(fast) {
                continue;
            }
            let straddles = fast.is_none_or(|(_, lo, hi)| lo <= 0.0 && hi >= 0.0);
            if !straddles {
                crate::work::add(work.max(1));
                return false;
            }
            work = work.saturating_add((e - s) as u64 + 1);
            if !ok(compute_reduced_cost_interval(
                self.input.obj[j],
                rows,
                vals,
                shifted_duals,
            )) {
                crate::work::add(work.max(1));
                return false;
            }
        }
        crate::work::add(work.max(1));
        true
    }

    fn eval_candidate(&self, shifted: &[f64], scratch: &mut SafeDualScratch) -> Option<f64> {
        if !self.precheck(shifted) {
            return None;
        }
        let b = eval_unscaled_safe_dual_into(
            self.input,
            shifted,
            SafeDualEvalRequest::safe_bound(self.need_rc),
            scratch,
        )
        .0?;
        scratch.row_duals.resize(shifted.len(), 0.0);
        scratch.row_duals.copy_from_slice(shifted);
        Some(b)
    }

    fn apply_shift_and_eval(
        &self,
        dy: &[f64],
        shifted: &mut Vec<f64>,
        scratch: &mut SafeDualScratch,
    ) -> Option<f64> {
        shifted.resize(self.basis.base_duals.len(), 0.0);
        for (i, slot) in shifted.iter_mut().enumerate() {
            *slot = clamp_row_dual(
                self.basis.base_duals[i] + dy[i] * self.basis.row_scale[i],
                self.input.row_lhs[i],
                self.input.row_rhs[i],
            );
        }
        self.eval_candidate(shifted, scratch)
    }

    fn try_radial(&self, shifted: &mut Vec<f64>, scratch: &mut SafeDualScratch) -> Option<f64> {
        let (mut req, mut max_alpha) = (0.0_f64, 1e-3_f64);
        for &j in self.unbounded {
            let (lb, ub) = (self.input.col_lb[j], self.input.col_ub[j]);
            let (rc, obj) = (self.col_base_rc(j), self.input.obj[j]);
            if !rc.is_finite() || !obj.is_finite() {
                return None;
            }
            let (lb_fin, ub_fin) = (lb.is_finite(), ub.is_finite());
            if !(lb_fin ^ ub_fin) {
                if term_bound_down(rc, lb, ub).is_none() || obj != 0.0 {
                    return None;
                }
                continue;
            }
            let sign = if lb_fin { 1.0 } else { -1.0 };
            let (s_rc, s_obj) = (sign * rc, sign * obj);
            if term_bound_down(rc, lb, ub).is_none() {
                let need = (s_rc < 0.0 && s_obj > 0.0)
                    .then_some((-s_rc) / s_obj)
                    .filter(|v| v.is_finite())?;
                req = req.max(need);
            } else if s_obj < 0.0 {
                max_alpha = max_alpha.min(s_rc / (s_rc - s_obj));
            }
        }
        let ok_all = |s: &[f64]| s.iter().all(|v| v.is_finite());
        let finite_base = ok_all(self.input.obj)
            && self
                .basis
                .base_rc
                .map_or_else(|| ok_all(self.basis.base_duals), ok_all);
        if req > max_alpha || max_alpha <= 0.0 || !finite_base {
            return None;
        }
        let cands = if req > 0.0 {
            let b = req.max(1e-12);
            [b * 2.0, b * 8.0]
        } else {
            [1e-12, 1e-9]
        };
        shifted.resize(self.basis.base_duals.len(), 0.0);
        for alpha in cands.into_iter().filter(|&a| a <= max_alpha) {
            for (i, slot) in shifted.iter_mut().enumerate() {
                *slot = clamp_row_dual(
                    (1.0 - alpha) * self.basis.base_duals[i],
                    self.input.row_lhs[i],
                    self.input.row_rhs[i],
                );
            }
            if let Some(b) = self.eval_candidate(shifted, scratch) {
                return Some(b);
            }
        }
        None
    }

    fn build_btran_rhs(&self, eps: f64, check_pure: bool, dy: &mut [f64]) -> (bool, bool) {
        let n = self.input.obj.len();
        dy.fill(0.0);
        let (mut any_rhs, mut pure) = (false, check_pure);
        for (p, &v) in self.basis.basic_vars.iter().enumerate() {
            if v >= n || !(self.input.col_lb[v].is_finite() ^ self.input.col_ub[v].is_finite()) {
                continue;
            }
            let sign = if self.input.col_lb[v].is_finite() {
                1.0
            } else {
                -1.0
            };
            let signed_rc = sign * self.col_base_rc(v);
            let abs_c = 1.0 + self.input.obj[v].abs();
            let (scale_mag, max_shift) = (eps * abs_c, 1e-4 * abs_c);
            if signed_rc <= scale_mag {
                let viol_4 = (-signed_rc).max(0.0) * 4.0;
                let shift = scale_mag.max(viol_4);
                if shift <= max_shift {
                    dy[p] = -sign * shift * self.basis.col_scale[v];
                    any_rhs = true;
                    if viol_4 > scale_mag || 1e-7 * abs_c > max_shift {
                        pure = false;
                    }
                } else {
                    pure = false;
                }
            } else if signed_rc <= 1e-7 * abs_c {
                pure = false;
            }
        }
        (any_rhs, pure)
    }

    fn try_free_var(
        &self,
        dy: &mut Vec<f64>,
        shifted: &mut Vec<f64>,
        scratch: &mut SafeDualScratch,
        btran_dense: &mut impl FnMut(&mut [f64]),
    ) -> Option<f64> {
        let (m, n) = (self.basis.base_duals.len(), self.input.obj.len());
        if !self.basis.basic_vars.iter().any(|&v| {
            v < n && !self.input.col_lb[v].is_finite() && !self.input.col_ub[v].is_finite()
        }) {
            return None;
        }
        dy.resize(m, 0.0);
        let mut any_rhs = false;
        for (p, &v) in self.basis.basic_vars.iter().enumerate() {
            let r_p = if v < n {
                let (s, e) = (self.input.csc.starts[v], self.input.csc.starts[v + 1]);
                compute_reduced_cost_interval(
                    self.input.obj[v],
                    &self.input.csc.rows[s..e],
                    &self.input.csc.vals[s..e],
                    self.basis.base_duals,
                )
                .map_or(0.0, |(mid, _, _)| mid * self.basis.col_scale[v])
            } else {
                self.basis.base_duals[v - n] / self.basis.row_scale[v - n]
            };
            let ok = r_p != 0.0 && r_p.is_finite();
            dy[p] = if ok { r_p } else { 0.0 };
            any_rhs |= ok;
        }
        if !any_rhs {
            return None;
        }
        btran_dense(dy);
        self.apply_shift_and_eval(dy, shifted, scratch)
    }

    fn try_btran_shift(
        &self,
        dy: &mut Vec<f64>,
        shifted: &mut Vec<f64>,
        scratch: &mut SafeDualScratch,
        btran_dense: &mut impl FnMut(&mut [f64]),
    ) -> Option<f64> {
        let n = self.input.obj.len();
        if !self.basis.basic_vars.iter().any(|&v| {
            v < n && (self.input.col_lb[v].is_finite() ^ self.input.col_ub[v].is_finite())
        }) {
            return None;
        }
        dy.resize(self.basis.base_duals.len(), 0.0);
        let mut reusable_scale: Option<f64> = None;
        for (idx, eps) in [1e-10_f64, 1e-7_f64].into_iter().enumerate() {
            if idx == 1
                && let Some(factor) = reusable_scale
            {
                for v in dy.iter_mut() {
                    *v *= factor;
                }
            } else {
                let (any_rhs, pure_scale) = self.build_btran_rhs(eps, idx == 0, dy);
                if !any_rhs {
                    break;
                }
                btran_dense(dy);
                if idx == 0 && pure_scale {
                    reusable_scale = Some(1e-7 / 1e-10);
                }
            }
            if let Some(b) = self.apply_shift_and_eval(dy, shifted, scratch) {
                return Some(b);
            }
        }
        None
    }
}

/// Zero-allocation dual-certificate recovery writing recovered duals/RCs into `scratch`
/// on success and returning the certified safe dual lower bound.
pub(crate) fn try_recover_safe_dual_into(
    input: &SafeDualInput<'_>,
    basis: &RecoverBasis<'_>,
    need_rc: bool,
    scratch: &mut SafeDualScratch,
    mut btran_dense: impl FnMut(&mut [f64]),
) -> Option<f64> {
    let (m, n) = (basis.base_duals.len(), input.obj.len());
    if m == 0 {
        return None;
    }
    crate::work::add((n + m).max(1) as u64);

    let (mut unbounded, mut dy, mut shifted) = (
        std::mem::take(&mut scratch.unbounded_cols),
        std::mem::take(&mut scratch.dy),
        std::mem::take(&mut scratch.shifted_duals),
    );
    unbounded.clear();
    unbounded
        .extend((0..n).filter(|&j| !input.col_lb[j].is_finite() || !input.col_ub[j].is_finite()));

    let ctx = RecoverCtx {
        input,
        basis,
        unbounded: &unbounded,
        need_rc,
    };
    let result = if unbounded.is_empty() {
        ctx.try_radial(&mut shifted, scratch)
    } else {
        ctx.try_free_var(&mut dy, &mut shifted, scratch, &mut btran_dense)
            .or_else(|| ctx.try_btran_shift(&mut dy, &mut shifted, scratch, &mut btran_dense))
            .or_else(|| ctx.try_radial(&mut shifted, scratch))
    };

    (scratch.unbounded_cols, scratch.dy, scratch.shifted_duals) = (unbounded, dy, shifted);
    result
}
