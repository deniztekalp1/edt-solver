//! Fast Harris two-pass dual ratio test with `O(k)` non-flipping fast path and
//! lazy min-heap Harris-group bound-flipping ratio test (BFRT).

use crate::lp::dual_simplex::PIVOT_TOL;
use crate::lp::{DualSimplexSolver, VarStatus};

/// Compact signed movement direction for hot pricing and ratio-test loops:
/// `0` = basic or fixed, `1` = `AtLower`, `-1` = `AtUpper`, `2` = `Zero` (free).
#[inline]
#[must_use]
pub(super) const fn status_move_dir(st: VarStatus) -> i8 {
    match st {
        VarStatus::AT_LOWER => 1,
        VarStatus::AT_UPPER => -1,
        VarStatus::ZERO => 2,
        _ => 0,
    }
}

/// Compact 24-byte dual ratio-test candidate (indices, `|alpha_eff|`, and exact ratio).
#[derive(Debug, Clone, Copy)]
pub(super) struct RatioCandidate {
    pub(super) var: usize,
    pub(super) abs_alpha: f64,
    pub(super) ratio: f64,
}

impl RatioCandidate {
    pub(super) const ZERO: Self = Self {
        var: 0,
        abs_alpha: 0.0,
        ratio: 0.0,
    };
}

#[inline]
fn is_better_harris_pivot(cand: RatioCandidate, best: RatioCandidate) -> bool {
    if cand.abs_alpha > best.abs_alpha * (1.0 + 1e-12) {
        true
    } else if (cand.abs_alpha - best.abs_alpha).abs() <= 1e-12 * best.abs_alpha {
        cand.ratio < best.ratio
            || (cand.ratio.total_cmp(&best.ratio).is_eq() && cand.var < best.var)
    } else {
        false
    }
}

#[inline]
fn heap_lt(a: RatioCandidate, b: RatioCandidate) -> bool {
    a.ratio < b.ratio || (a.ratio.total_cmp(&b.ratio).is_eq() && a.var < b.var)
}

#[inline]
fn heap_sift_down(heap: &mut [RatioCandidate], mut i: usize) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let mut smallest = i;
        if heap_lt(heap[left], heap[smallest]) {
            smallest = left;
        }
        if right < n && heap_lt(heap[right], heap[smallest]) {
            smallest = right;
        }
        if smallest == i {
            break;
        }
        heap.swap(i, smallest);
        i = smallest;
    }
}

fn make_min_heap(heap: &mut [RatioCandidate]) {
    if heap.len() <= 1 {
        return;
    }
    for i in (0..heap.len() / 2).rev() {
        heap_sift_down(heap, i);
    }
}

#[inline]
fn heap_pop(heap: &mut Vec<RatioCandidate>) -> Option<RatioCandidate> {
    if heap.is_empty() {
        return None;
    }
    let last = heap.len() - 1;
    heap.swap(0, last);
    let out = heap.pop();
    if !heap.is_empty() {
        heap_sift_down(heap, 0);
    }
    out
}

impl DualSimplexSolver {
    /// Pass 1 (branch-free candidate filter, 0 divisions) and Pass 2 (1 division per candidate,
    /// skipping the relaxed Harris division whenever `ratio >= theta0`).
    fn collect_ratio_candidates(&mut self, leaving_sign: f64, d_tol: f64) -> (usize, f64, bool) {
        let cnt = self.row_alpha_idx.len();
        if self.candidates.len() < cnt {
            self.candidates.resize(cnt, RatioCandidate::ZERO);
        }
        let move_dir = &self.move_dir;
        let row_vals = &self.row_alpha_vals;
        let rc = &self.reduced_costs;
        let cands = &mut self.candidates;

        let mut nc = 0usize;
        let mut has_free = false;
        for &j in &self.row_alpha_idx {
            let mv = move_dir[j];
            let a = row_vals[j];
            let dj = rc[j];
            let is_free = mv == 2;
            let mv_f = f64::from(mv);
            let aa = if is_free {
                a.abs()
            } else {
                (leaving_sign * mv_f) * a
            };
            let dj_eff = if is_free { 0.0 } else { mv_f * dj };
            let keep = u8::from(mv != 0) & u8::from(aa > PIVOT_TOL);
            cands[nc] = RatioCandidate {
                var: j,
                abs_alpha: aa,
                ratio: dj_eff,
            };
            nc += usize::from(keep);
            has_free |= (keep & u8::from(is_free)) != 0;
        }

        let mut theta0 = f64::INFINITY;
        for cand in &mut cands[..nc] {
            let aa = cand.abs_alpha;
            let dj_pos = cand.ratio.max(0.0);
            let ratio = dj_pos / aa;
            cand.ratio = ratio;
            if ratio < theta0 {
                let harris = (dj_pos + d_tol) / aa;
                if harris < theta0 {
                    theta0 = harris;
                }
            }
        }

        (nc, theta0, has_free)
    }

    /// Harris two-pass dual ratio test with `O(k)` non-flipping fast path and Harris-group BFRT.
    ///
    /// Returns `Some((entering_var, alpha_pq, has_flips))` with any flips stored in `self.flips_buf`.
    pub(super) fn dual_ratio_test(
        &mut self,
        leaving_sign: f64,
        violation: f64,
        perturbed: bool,
        bland: bool,
    ) -> Option<(usize, f64, bool)> {
        let d_tol = if perturbed {
            self.dual_tol() * 0.005
        } else {
            self.dual_tol()
        };
        self.flips_buf.clear();

        let (nc, theta0, has_free) = self.collect_ratio_candidates(leaving_sign, d_tol);
        if nc == 0 {
            return None;
        }

        // Any eligible free variable enters immediately (largest |alpha|, smallest index on tie).
        if has_free {
            let mut best_free: Option<(usize, f64)> = None;
            for cand in &self.candidates[..nc] {
                if self.move_dir[cand.var] == 2 {
                    let j = cand.var;
                    let aa = cand.abs_alpha;
                    if best_free
                        .is_none_or(|(bj, ba)| aa > ba || (aa.total_cmp(&ba).is_eq() && j < bj))
                    {
                        best_free = Some((j, aa));
                    }
                }
            }
            if let Some((q, _)) = best_free {
                return Some((q, self.row_alpha_vals[q], false));
            }
        }

        // Bland's rule: exact minimum ratio, ties to smallest index, no bound flips.
        if bland {
            let mut best = self.candidates[0];
            for &cand in &self.candidates[1..nc] {
                if cand
                    .ratio
                    .total_cmp(&best.ratio)
                    .then_with(|| cand.var.cmp(&best.var))
                    .is_lt()
                {
                    best = cand;
                }
            }
            return Some((best.var, self.row_alpha_vals[best.var], false));
        }

        // O(nc) zero-movement Group-0 scan: find best Harris pivot and total Group-0 slope.
        let p_tol = self.config.primal_tol;
        let theta_lim = theta0 + 1e-15;
        let mut best0: Option<RatioCandidate> = None;
        let mut group0_count = 0usize;
        let mut group0_slope = 0.0_f64;
        for &cand in &self.candidates[..nc] {
            if cand.ratio <= theta_lim {
                group0_count += 1;
                if best0.is_none_or(|b| is_better_harris_pivot(cand, b)) {
                    best0 = Some(cand);
                }
                group0_slope += cand.abs_alpha * (self.ub[cand.var] - self.lb[cand.var]);
            }
        }
        let best0 = best0?;

        // Non-flipping fast path (most iterations): no partition, no heap, no flips.
        if !(violation - group0_slope > p_tol && group0_slope.is_finite() && group0_count < nc) {
            return Some((best0.var, self.row_alpha_vals[best0.var], false));
        }

        Some(self.run_bfrt_groups(nc, theta_lim, d_tol, violation - group0_slope, best0))
    }

    fn run_bfrt_groups(
        &mut self,
        nc: usize,
        theta_lim: f64,
        d_tol: f64,
        mut rem_viol: f64,
        fallback_best: RatioCandidate,
    ) -> (usize, f64, bool) {
        let p_tol = self.config.primal_tol;

        // Partition Group 0 (ratio <= theta_lim) into `candidates[..flip_end]`.
        let mut flip_end = 0usize;
        for i in 0..nc {
            if self.candidates[i].ratio <= theta_lim {
                self.candidates.swap(flip_end, i);
                flip_end += 1;
            }
        }

        // Build a min-heap over the remaining candidates `[flip_end..nc]`.
        self.cand_heap.clear();
        for &cand in &self.candidates[flip_end..nc] {
            if cand.ratio.is_nan() {
                return (
                    fallback_best.var,
                    self.row_alpha_vals[fallback_best.var],
                    false,
                );
            }
            self.cand_heap.push(cand);
        }
        make_min_heap(&mut self.cand_heap);

        let mut best_cand = fallback_best;
        while let Some(c0) = heap_pop(&mut self.cand_heap) {
            let g_start = flip_end;
            let mut g_end = g_start;
            self.candidates[g_end] = c0;
            g_end += 1;
            let mut theta = c0.ratio + d_tol / c0.abs_alpha;
            while let Some(&top) = self.cand_heap.first() {
                if top.ratio > theta + 1e-15 {
                    break;
                }
                if let Some(c) = heap_pop(&mut self.cand_heap) {
                    self.candidates[g_end] = c;
                    g_end += 1;
                    let h = c.ratio + d_tol / c.abs_alpha;
                    if h < theta {
                        theta = h;
                    }
                }
            }

            let mut gq = self.candidates[g_start];
            let mut group_slope = gq.abs_alpha * (self.ub[gq.var] - self.lb[gq.var]);
            for &cand in &self.candidates[g_start + 1..g_end] {
                if is_better_harris_pivot(cand, gq) {
                    gq = cand;
                }
                group_slope += cand.abs_alpha * (self.ub[cand.var] - self.lb[cand.var]);
            }

            if rem_viol - group_slope > p_tol
                && group_slope.is_finite()
                && !self.cand_heap.is_empty()
            {
                rem_viol -= group_slope;
                flip_end = g_end;
            } else {
                best_cand = gq;
                break;
            }
        }

        for cand in &self.candidates[..flip_end] {
            self.flips_buf.push(cand.var);
        }
        let q = best_cand.var;
        (q, self.row_alpha_vals[q], !self.flips_buf.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{LpProblem, VarStatus};
    use crate::problem::ObjSense;

    fn make_solver_with_cols(n: usize) -> DualSimplexSolver {
        let lp = LpProblem {
            num_cols: n,
            num_rows: 1,
            orig_sense: ObjSense::Minimize,
            min_obj_offset: 0.0,
            trivially_infeasible: false,
            obj: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![1.0; n],
            row_lhs: vec![0.0],
            row_rhs: vec![10.0],
            col_starts: (0..=n).collect(),
            col_rows: vec![0; n],
            col_vals: vec![1.0; n],
            row_starts: vec![0, n],
            row_cols: (0..n).collect(),
            row_vals: vec![1.0; n],
            orig_row_map: vec![Some(0)],
        };
        DualSimplexSolver::new(&lp, true)
    }

    #[test]
    fn non_flipping_harris_picks_largest_pivot_within_theta0() {
        let mut solver = make_solver_with_cols(4);
        for j in 0..4 {
            solver.set_var_status(j, VarStatus::AT_LOWER);
            solver.lb[j] = 0.0;
            solver.ub[j] = 10.0;
        }
        solver.row_alpha_idx = vec![0, 1, 2, 3];
        // leaving_sign = -1 => eligible AT_LOWER need alpha < 0.
        solver.row_alpha_vals[0] = -0.1;
        solver.row_alpha_vals[1] = -2.0;
        solver.row_alpha_vals[2] = -0.5;
        solver.row_alpha_vals[3] = 1.0; // wrong sign, ignored
        solver.reduced_costs[0] = 0.1; // ratio = 1.0
        solver.reduced_costs[1] = 2.0 + 1e-8; // ratio = 1.0 + 5e-9 <= theta0 (1.0 + 1e-6/0.1)
        solver.reduced_costs[2] = 5.0; // ratio = 10.0

        let res = solver.dual_ratio_test(-1.0, 0.5, false, false);
        assert!(res.is_some());
        if let Some((q, alpha, has_flips)) = res {
            assert_eq!(q, 1);
            assert!((alpha - (-2.0)).abs() < 1e-15);
            assert!(!has_flips);
        }
        assert_eq!(solver.flips_buf, [] as [usize; 0]);
    }

    #[test]
    fn bfrt_flips_multiple_harris_groups_and_stops_at_blocking_group() {
        let mut solver = make_solver_with_cols(4);
        for j in 0..4 {
            solver.set_var_status(j, VarStatus::AT_LOWER);
            solver.lb[j] = 0.0;
            solver.ub[j] = 1.0;
        }
        solver.ub[3] = f64::INFINITY;
        solver.row_alpha_idx = vec![0, 1, 2, 3];
        solver.row_alpha_vals[0] = -1.0;
        solver.row_alpha_vals[1] = -1.0;
        solver.row_alpha_vals[2] = -2.0;
        solver.row_alpha_vals[3] = -1.0;
        // Ratios: j=0 -> 1.0 (G0, slope 1), j=1 -> 2.0 (G1, slope 1), j=2 -> 3.0 (G2, slope 2), j=3 -> 4.0
        solver.reduced_costs[0] = 1.0;
        solver.reduced_costs[1] = 2.0;
        solver.reduced_costs[2] = 6.0;
        solver.reduced_costs[3] = 4.0;

        // Violation = 3.5: G0 flips (rem 2.5), G1 flips (rem 1.5), G2 has slope 2.0 >= 1.5 => stop at j=2!
        let res = solver.dual_ratio_test(-1.0, 3.5, false, false);
        assert!(res.is_some());
        if let Some((q, alpha, has_flips)) = res {
            assert_eq!(q, 2);
            assert!((alpha - (-2.0)).abs() < 1e-15);
            assert!(has_flips);
        }
        let mut flips = solver.flips_buf.clone();
        flips.sort_unstable();
        assert_eq!(flips, vec![0, 1]);
    }

    #[test]
    fn bfrt_never_flips_last_group_even_when_total_slope_below_violation() {
        let mut solver = make_solver_with_cols(2);
        for j in 0..2 {
            solver.set_var_status(j, VarStatus::AT_LOWER);
            solver.lb[j] = 0.0;
            solver.ub[j] = 1.0;
        }
        solver.row_alpha_idx = vec![0, 1];
        solver.row_alpha_vals[0] = -1.0;
        solver.row_alpha_vals[1] = -1.0;
        solver.reduced_costs[0] = 1.0;
        solver.reduced_costs[1] = 3.0;

        let res = solver.dual_ratio_test(-1.0, 100.0, false, false);
        assert!(res.is_some());
        if let Some((q, _, has_flips)) = res {
            assert_eq!(q, 1);
            assert!(has_flips);
        }
        assert_eq!(solver.flips_buf, vec![0]);
    }

    #[test]
    fn free_var_and_bland_rule_never_flip() {
        let mut solver = make_solver_with_cols(3);
        solver.set_var_status(0, VarStatus::AT_LOWER);
        solver.set_var_status(1, VarStatus::AT_LOWER);
        solver.set_var_status(2, VarStatus::ZERO);
        solver.row_alpha_idx = vec![0, 1, 2];
        solver.row_alpha_vals[0] = -1.0;
        solver.row_alpha_vals[1] = -2.0;
        solver.row_alpha_vals[2] = 0.5;
        solver.reduced_costs[0] = 1.0;
        solver.reduced_costs[1] = 2.0;
        solver.reduced_costs[2] = 0.0;

        let res = solver.dual_ratio_test(-1.0, 50.0, false, false);
        assert!(res.is_some());
        if let Some((q, _, has_flips)) = res {
            assert_eq!(q, 2);
            assert!(!has_flips);
        }

        solver.set_var_status(2, VarStatus::FIXED);
        // Bland: j=0 and j=1 both have ratio 1.0 => picks smaller index 0 with no flips.
        let res_bland = solver.dual_ratio_test(-1.0, 50.0, false, true);
        assert!(res_bland.is_some());
        if let Some((q_bland, _, flips_bland)) = res_bland {
            assert_eq!(q_bland, 0);
            assert!(!flips_bland);
        }
    }
}
