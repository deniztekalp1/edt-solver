use crate::lp::LpProblem;
use crate::search::feas_jump::{FEAS_TOL, FjState};
use crate::search::local_model::{
    BOUND_TOL, COEFF_EPS, clamp_bounds, is_binary_domain, row_violation, viol_progress_score,
};

const GOOD_VARS_MAX_NEIGHBORS: usize = 256;
const GOOD_VARS_ROW_FULL_CAP: usize = 256;
const GOOD_VARS_INIT_CAP: usize = 16_384;
const MAX_SCAN_ROWS_BASE: usize = 32;
const MAX_ROW_SAMPLE: usize = 32;

pub(super) type ObjStepGoal = Option<(f64, f64)>;

#[inline]
fn row_viol_dir_and_gap(lp: &LpProblem, r: usize, act_r: f64) -> (bool, f64) {
    let need_inc = lp.row_lhs[r].is_finite() && act_r < lp.row_lhs[r] - FEAS_TOL;
    let bound = if need_inc {
        lp.row_lhs[r]
    } else {
        lp.row_rhs[r]
    };
    (need_inc, bound - act_r)
}

#[inline]
fn row_step_target(cur_x: f64, gap: f64, a: f64, lb: f64, ub: f64, is_int: bool) -> f64 {
    let raw = cur_x + gap / a;
    let rounded = if !is_int {
        raw
    } else if raw > cur_x {
        raw.ceil()
    } else {
        raw.floor()
    };
    clamp_bounds(rounded, lb, ub)
}

#[inline]
fn push_unique_cand(cands: &mut [f64; 10], n: &mut usize, raw: f64, lb: f64, ub: f64, cur_x: f64) {
    let v = clamp_bounds(raw, lb, ub);
    if *n < cands.len()
        && v.is_finite()
        && (v - cur_x).abs() > COEFF_EPS
        && !cands[..*n].iter().any(|&old| (old - v).abs() <= 1e-9)
    {
        cands[*n] = v;
        *n += 1;
    }
}

impl FjState<'_> {
    #[inline]
    pub(super) fn can_help_row(&self, col: usize, coeff: f64, need_increase: bool) -> bool {
        if coeff.abs() <= COEFF_EPS || self.assign.is_fixed(col) {
            return false;
        }
        if (coeff > 0.0) == need_increase {
            self.assign.x[col] < self.assign.col_ub[col] - BOUND_TOL
        } else {
            self.assign.x[col] > self.assign.col_lb[col] + BOUND_TOL
        }
    }

    #[inline]
    pub(super) fn set_good_var(&mut self, j: usize, val: f64, score: f64, obj_imp: f64) {
        (
            self.cands.var_jump_val[j],
            self.cands.var_jump_score[j],
            self.cands.var_jump_obj[j],
        ) = (val, score, obj_imp);
        let is_good =
            score > 1e-9 && (val - self.assign.x[j]).abs() > COEFF_EPS && !self.assign.is_fixed(j);
        self.cands.good.set(j, is_good);
    }

    #[inline]
    pub(super) fn eval_scale_free_jump_score(
        &self,
        lp: &LpProblem,
        j: usize,
        cand_v: f64,
        goal: ObjStepGoal,
    ) -> (f64, f64) {
        let delta = cand_v - self.assign.x[j];
        if delta.abs() <= COEFF_EPS {
            return (0.0, 0.0);
        }
        let c_j = lp.obj[j];
        let mut score = goal.map_or(0.0, |(cut, weight)| {
            let v0 = (self.assign.cur_min_obj - cut).max(0.0);
            let v1 = (self.assign.cur_min_obj + c_j * delta - cut).max(0.0);
            viol_progress_score(
                if v0 > 1e-9 { v0 } else { 0.0 },
                if v1 > 1e-9 { v1 } else { 0.0 },
                weight,
                0.5,
            )
        });
        for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
            let r = lp.col_rows[pos];
            let (old_a, lhs, rhs) = (self.assign.act[r], lp.row_lhs[r], lp.row_rhs[r]);
            score += viol_progress_score(
                row_violation(old_a, lhs, rhs),
                row_violation(old_a + lp.col_vals[pos] * delta, lhs, rhs),
                self.weights.step_w[r],
                0.5,
            );
        }
        (score, -c_j * delta)
    }

    pub(super) fn best_feas_jump_for_var(
        &mut self,
        lp: &LpProblem,
        j: usize,
        var_is_int: bool,
        goal: ObjStepGoal,
        work_ops: &mut u64,
    ) -> (f64, f64, f64) {
        let (lb, ub, cur_x) = (
            self.assign.col_lb[j],
            self.assign.col_ub[j],
            self.assign.x[j],
        );
        let (start, end) = (lp.col_starts[j], lp.col_starts[j + 1]);
        let col_len = end - start;
        *work_ops += (col_len as u64).max(1);

        if is_binary_domain(var_is_int, lb, ub) {
            let cand_v = if cur_x < 0.5 { 1.0 } else { 0.0 };
            let (score, obj_imp) = self.eval_scale_free_jump_score(lp, j, cand_v, goal);
            return (cand_v, score, obj_imp);
        }

        let (mut cands, mut n_cands) = ([0.0_f64; 10], 0usize);
        for pos in start..end {
            let (r, a) = (lp.col_rows[pos], lp.col_vals[pos]);
            if self.assign.viol.contains(r) && a.abs() > COEFF_EPS {
                let (_, gap) = row_viol_dir_and_gap(lp, r, self.assign.act[r]);
                push_unique_cand(
                    &mut cands,
                    &mut n_cands,
                    row_step_target(cur_x, gap, a, lb, ub, var_is_int),
                    lb,
                    ub,
                    cur_x,
                );
                if n_cands >= 8 {
                    break;
                }
            }
        }
        if let Some((cut, _)) = goal
            && lp.obj[j].abs() > COEFF_EPS
            && self.assign.cur_min_obj > cut + 1e-9
        {
            let t = row_step_target(
                cur_x,
                cut - self.assign.cur_min_obj,
                lp.obj[j],
                lb,
                ub,
                var_is_int,
            );
            push_unique_cand(&mut cands, &mut n_cands, t, lb, ub, cur_x);
            let lim = if lp.obj[j] > 0.0 { lb } else { ub };
            if lim.is_finite() {
                push_unique_cand(&mut cands, &mut n_cands, lim, lb, ub, cur_x);
            }
        }
        if n_cands == 0 {
            return (cur_x, 0.0, 0.0);
        }
        if n_cands >= 2 {
            let (sweep_v, _, _) = self.best_jump_for_var(lp, j, var_is_int, None, 0.0, work_ops);
            push_unique_cand(&mut cands, &mut n_cands, sweep_v, lb, ub, cur_x);
        }

        let (mut best_v, mut best_sc, mut best_oi) = (cur_x, 0.0_f64, f64::NEG_INFINITY);
        for &cv in &cands[..n_cands] {
            *work_ops += col_len as u64;
            let (sc, oi) = self.eval_scale_free_jump_score(lp, j, cv, goal);
            if sc > best_sc + 1e-9 || ((sc - best_sc).abs() <= 1e-9 && oi > best_oi + 1e-9) {
                (best_v, best_sc, best_oi) = (cv, sc, oi);
            }
        }
        (
            best_v,
            best_sc,
            if best_oi.is_finite() { best_oi } else { 0.0 },
        )
    }

    fn scan_row_into_cands(
        &mut self,
        lp: &LpProblem,
        r: usize,
        row_cap: usize,
        var_cap: usize,
        include_good: bool,
    ) -> u64 {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        let rlen = end - start;
        if rlen == 0 {
            return 0;
        }
        let is_viol = self.assign.viol.contains(r);
        let need_inc = is_viol && row_viol_dir_and_gap(lp, r, self.assign.act[r]).0;
        let limit = rlen.min(row_cap);
        for k in 0..limit {
            let off = if rlen <= row_cap {
                k
            } else {
                (self.next_u64() as usize) % rlen
            };
            let pos = start + off;
            let c = lp.row_cols[pos];
            if !self.cands.list.is_marked(c)
                && !self.assign.is_fixed(c)
                && ((include_good && self.cands.good.contains(c))
                    || (is_viol && self.can_help_row(c, lp.row_vals[pos], need_inc)))
            {
                self.cands.list.insert(c);
                if self.cands.list.items.len() >= var_cap {
                    break;
                }
            }
        }
        limit as u64
    }

    fn refresh_good_from_list(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        goal: ObjStepGoal,
        work_ops: &mut u64,
        budget: u64,
    ) {
        for idx in 0..self.cands.list.items.len() {
            if *work_ops >= budget {
                break;
            }
            let j = self.cands.list.items[idx];
            let (v, sc, oi) = self.best_feas_jump_for_var(lp, j, is_int[j], goal, work_ops);
            self.set_good_var(j, v, sc, oi);
        }
    }

    pub(super) fn init_good_vars(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        goal: ObjStepGoal,
        work_ops: &mut u64,
        budget: u64,
    ) {
        self.cands.reset_good();
        self.cands.list.reset();
        let num_viol = self.assign.viol.items.len();
        for s in 0..num_viol.min(1_024) {
            let idx = if num_viol <= 1_024 {
                s
            } else {
                (self.next_u64() as usize) % num_viol
            };
            let r = self.assign.viol.items[idx];
            self.scan_row_into_cands(lp, r, GOOD_VARS_ROW_FULL_CAP, GOOD_VARS_INIT_CAP, false);
            if self.cands.list.items.len() >= GOOD_VARS_INIT_CAP {
                break;
            }
        }
        self.refresh_good_from_list(lp, is_int, goal, work_ops, budget);
    }

    pub(super) fn pick_best_good_var(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        step: u64,
        last_moved: &[u64],
        goal: ObjStepGoal,
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        for _ in 0..4 {
            let len = self.cands.good.items.len();
            if len == 0 {
                return None;
            }
            let mut best: Option<(u8, f64, f64, usize, f64)> = None;
            for k in 0..len.min(48) {
                let idx = if len <= 48 {
                    k
                } else {
                    (self.next_u64() as usize) % len
                };
                let j = self.cands.good.items[idx];
                let (sc, v, oi) = (
                    self.cands.var_jump_score[j],
                    self.cands.var_jump_val[j],
                    self.cands.var_jump_obj[j],
                );
                if sc <= 1e-9 || (v - self.assign.x[j]).abs() <= COEFF_EPS {
                    continue;
                }
                let tabu = u8::from(step.saturating_sub(last_moved[j]) <= 2);
                let better = best.is_none_or(|(bt, bs, bo, bj, _)| {
                    tabu < bt
                        || (tabu == bt
                            && (sc > bs * (1.0 + 1e-9)
                                || ((sc - bs).abs() <= 1e-9 * bs.max(1.0)
                                    && (oi > bo + 1e-9 || ((oi - bo).abs() <= 1e-9 && j < bj)))))
                });
                if better {
                    best = Some((tabu, sc, oi, j, v));
                }
            }
            let (_, _, _, j, v) = best?;
            *work_ops += ((lp.col_starts[j + 1] - lp.col_starts[j]) as u64).max(1);
            if self.eval_scale_free_jump_score(lp, j, v, goal).0 > 1e-9 {
                return Some((j, v));
            }
            let (nv, nsc, noi) = self.best_feas_jump_for_var(lp, j, is_int[j], goal, work_ops);
            self.set_good_var(j, nv, nsc, noi);
            if nsc > 1e-9 && (nv - self.assign.x[j]).abs() > COEFF_EPS {
                return Some((j, nv));
            }
        }
        None
    }

    pub(super) fn refresh_dirty_neighbors(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        moved_j: usize,
        goal: ObjStepGoal,
        work_ops: &mut u64,
    ) {
        self.cands.list.reset();
        self.cands.list.insert(moved_j);
        for idx in 0..self.meta.dirty.items.len() {
            let r = self.meta.dirty.items[idx];
            let rlen = lp.row_starts[r + 1] - lp.row_starts[r];
            let cap = if rlen <= GOOD_VARS_ROW_FULL_CAP {
                rlen
            } else {
                64
            };
            self.scan_row_into_cands(lp, r, cap, GOOD_VARS_MAX_NEIGHBORS, true);
            if self.cands.list.items.len() >= GOOD_VARS_MAX_NEIGHBORS {
                break;
            }
        }
        self.refresh_good_from_list(lp, is_int, goal, work_ops, u64::MAX);
    }

    pub(super) fn collect_candidates(
        &mut self,
        lp: &LpProblem,
        use_step_w: bool,
        work_ops: &mut u64,
    ) {
        self.cands.list.reset();
        let (num_viol, max_cands) = (self.assign.viol.items.len(), self.cands.max_vars);
        let row_prio = |w: &super::FjWeights, r: usize| {
            if use_step_w {
                w.step_w[r]
            } else {
                w.row_w[r] * w.row_scale[r]
            }
        };
        for s in 0..num_viol.min(MAX_SCAN_ROWS_BASE) {
            let r = if num_viol <= MAX_SCAN_ROWS_BASE {
                self.assign.viol.items[s]
            } else if s < 8 {
                let idx0 = (self.next_u64() as usize) % num_viol;
                let mut best_r = self.assign.viol.items[idx0];
                let mut best_w = row_prio(&self.weights, best_r);
                for _ in 0..3 {
                    let idx_c = (self.next_u64() as usize) % num_viol;
                    let cand_r = self.assign.viol.items[idx_c];
                    let cand_w = row_prio(&self.weights, cand_r);
                    if cand_w > best_w {
                        (best_w, best_r) = (cand_w, cand_r);
                    }
                }
                best_r
            } else {
                let idx = (self.next_u64() as usize) % num_viol;
                self.assign.viol.items[idx]
            };
            *work_ops += self.scan_row_into_cands(lp, r, MAX_ROW_SAMPLE, max_cands, false);
            if self.cands.list.items.len() >= max_cands {
                return;
            }
        }
    }

    pub(super) fn refresh_viol_row_vars(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        goal: ObjStepGoal,
        work_ops: &mut u64,
    ) {
        self.collect_candidates(lp, true, work_ops);
        self.refresh_good_from_list(lp, is_int, goal, work_ops, u64::MAX);
    }

    fn scan_row_help_move(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        r: usize,
        scan_cap: usize,
        tabu_ctx: Option<(u64, &[u64])>,
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        let rlen = end - start;
        if rlen == 0 {
            return None;
        }
        let (need_inc, gap) = row_viol_dir_and_gap(lp, r, self.assign.act[r]);
        let checks = rlen.min(scan_cap);
        *work_ops += checks as u64;
        let offset = if tabu_ctx.is_none() {
            (self.next_u64() as usize) % rlen
        } else {
            0
        };
        let mut best: Option<(u8, u64, usize, f64)> = None;
        for k in 0..checks {
            let off = if tabu_ctx.is_none() {
                (offset + k) % rlen
            } else if rlen <= scan_cap {
                k
            } else {
                (self.next_u64() as usize) % rlen
            };
            let (j, a) = (lp.row_cols[start + off], lp.row_vals[start + off]);
            if !self.can_help_row(j, a, need_inc) {
                continue;
            }
            let new_val = row_step_target(
                self.assign.x[j],
                gap,
                a,
                self.assign.col_lb[j],
                self.assign.col_ub[j],
                is_int[j],
            );
            if (new_val - self.assign.x[j]).abs() <= COEFF_EPS {
                continue;
            }
            let Some((step, last_moved)) = tabu_ctx else {
                return Some((j, new_val));
            };
            let tp = u8::from(step.saturating_sub(last_moved[j]) <= 3);
            if best.is_none_or(|(bt, bl, _, _)| tp < bt || (tp == bt && last_moved[j] < bl)) {
                best = Some((tp, last_moved[j], j, new_val));
            }
        }
        best.map(|(_, _, j, v)| (j, v))
    }

    pub(super) fn select_fallback_kick(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        let num_viol = self.assign.viol.items.len();
        if num_viol == 0 {
            return None;
        }
        let idx = (self.next_u64() as usize) % num_viol;
        let r = self.assign.viol.items[idx];
        self.scan_row_help_move(lp, is_int, r, 512, None, work_ops)
    }

    pub(super) fn select_escape_move(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        step: u64,
        last_moved: &[u64],
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        let num_viol = self.assign.viol.items.len();
        if num_viol == 0 {
            return None;
        }
        let start = (self.next_u64() as usize) % num_viol;
        (0..num_viol.min(32)).find_map(|attempt| {
            let r = self.assign.viol.items[(start + attempt) % num_viol];
            self.scan_row_help_move(lp, is_int, r, 64, Some((step, last_moved)), work_ops)
        })
    }
}
