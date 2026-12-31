use crate::lp::LpProblem;
use crate::search::feas_jump::{
    BOUND_TOL, FEAS_TOL, FjState, MAX_WEIGHT_BEFORE_DECAY, clamp_to_bounds, row_violation,
};

const GOOD_VARS_MAX_NEIGHBORS: usize = 256;
const GOOD_VARS_ROW_FULL_CAP: usize = 256;
const GOOD_VARS_INIT_CAP: usize = 16_384;
const MAX_SCAN_ROWS_BASE: usize = 32;
const MAX_ROW_SAMPLE: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct ObjStepGoal {
    pub(super) cut: Option<f64>,
    pub(super) weight: f64,
}

impl FjState<'_> {
    #[inline]
    pub(super) fn can_help_row(&self, col: usize, coeff: f64, need_increase: bool) -> bool {
        if coeff.abs() <= 1e-12 || self.is_fixed(col) {
            return false;
        }
        let want_inc_x = (coeff > 0.0) == need_increase;
        if want_inc_x {
            !self.col_ub[col].is_finite() || self.x[col] < self.col_ub[col] - BOUND_TOL
        } else {
            !self.col_lb[col].is_finite() || self.x[col] > self.col_lb[col] + BOUND_TOL
        }
    }

    #[inline]
    pub(super) fn set_good_var(&mut self, j: usize, val: f64, score: f64, obj_imp: f64) {
        self.var_jump_val[j] = val;
        self.var_jump_score[j] = score;
        self.var_jump_obj[j] = obj_imp;
        let is_good = score > 1e-9 && (val - self.x[j]).abs() > 1e-12 && !self.is_fixed(j);
        let cur_pos = self.good_pos[j];
        if is_good && cur_pos == usize::MAX {
            self.good_pos[j] = self.good_vars.len();
            self.good_vars.push(j);
        } else if !is_good && cur_pos != usize::MAX {
            if let Some(moved) = self.good_vars.pop()
                && cur_pos < self.good_vars.len()
            {
                self.good_vars[cur_pos] = moved;
                self.good_pos[moved] = cur_pos;
            }
            self.good_pos[j] = usize::MAX;
        }
    }

    #[inline]
    pub(super) fn eval_scale_free_jump_score(
        &self,
        lp: &LpProblem,
        j: usize,
        cand_v: f64,
        goal: ObjStepGoal,
    ) -> (f64, f64) {
        let delta = cand_v - self.x[j];
        if delta.abs() <= 1e-12 {
            return (0.0, 0.0);
        }
        let c_j = lp.obj[j];
        let mut score = 0.0_f64;
        if let Some(cut) = goal.cut {
            let v0 = (self.cur_min_obj - cut).max(0.0);
            let v1 = (self.cur_min_obj + c_j * delta - cut).max(0.0);
            if v0 > 1e-9 && v1 <= 1e-9 {
                score += goal.weight;
            } else if v0 <= 1e-9 && v1 > 1e-9 {
                score -= goal.weight;
            } else if v0 > 1e-9 && v1 > 1e-9 {
                score += 0.5 * goal.weight * ((v0 - v1) / v0.max(v1));
            }
        }
        let start = lp.col_starts[j];
        let end = lp.col_starts[j + 1];
        for pos in start..end {
            let r = lp.col_rows[pos];
            let a = lp.col_vals[pos];
            let old_a = self.act[r];
            let new_a = old_a + a * delta;
            let lhs = lp.row_lhs[r];
            let rhs = lp.row_rhs[r];
            let v0 = row_violation(old_a, lhs, rhs);
            let v1 = row_violation(new_a, lhs, rhs);
            if v0 == 0.0 && v1 == 0.0 {
                continue;
            }
            let w = self.step_w[r];
            if v0 > 0.0 && v1 == 0.0 {
                score += w;
            } else if v0 == 0.0 && v1 > 0.0 {
                score -= w;
            } else {
                score += 0.5 * w * ((v0 - v1) / v0.max(v1));
            }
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
        let lb = self.col_lb[j];
        let ub = self.col_ub[j];
        let cur_x = self.x[j];
        let start = lp.col_starts[j];
        let end = lp.col_starts[j + 1];
        let col_len = end - start;
        *work_ops += (col_len as u64).max(1);

        if var_is_int && lb >= -BOUND_TOL && ub <= 1.0 + BOUND_TOL && (ub - lb) <= 1.0 + BOUND_TOL {
            let cand_v = if cur_x < 0.5 { 1.0 } else { 0.0 };
            let (score, obj_imp) = self.eval_scale_free_jump_score(lp, j, cand_v, goal);
            return (cand_v, score, obj_imp);
        }

        let mut cands = [0.0_f64; 10];
        let mut n_cands = 0usize;
        let push_cand = |cands: &mut [f64; 10], n_cands: &mut usize, raw: f64| {
            if *n_cands >= cands.len() || !raw.is_finite() {
                return;
            }
            let v = clamp_to_bounds(raw, lb, ub);
            if !v.is_finite() || (v - cur_x).abs() <= 1e-12 {
                return;
            }
            if cands[..*n_cands].iter().any(|&old| (old - v).abs() <= 1e-9) {
                return;
            }
            cands[*n_cands] = v;
            *n_cands += 1;
        };

        for pos in start..end {
            let r = lp.col_rows[pos];
            if self.viol_pos[r] == usize::MAX {
                continue;
            }
            let a = lp.col_vals[pos];
            if a.abs() <= 1e-12 {
                continue;
            }
            let need_inc = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
            let target_b = if need_inc {
                lp.row_lhs[r]
            } else {
                lp.row_rhs[r]
            };
            let raw = cur_x + (target_b - self.act[r]) / a;
            if var_is_int {
                if raw > cur_x {
                    push_cand(&mut cands, &mut n_cands, raw.ceil());
                } else {
                    push_cand(&mut cands, &mut n_cands, raw.floor());
                }
            } else {
                push_cand(&mut cands, &mut n_cands, raw);
            }
            if n_cands >= 8 {
                break;
            }
        }

        if n_cands == 0 {
            return (cur_x, 0.0, 0.0);
        }

        if n_cands >= 2 {
            let (sweep_v, _, _) = self.best_jump_for_var(lp, j, var_is_int, None, 0.0, work_ops);
            push_cand(&mut cands, &mut n_cands, sweep_v);
        }

        let mut best_v = cur_x;
        let mut best_score = 0.0_f64;
        let mut best_obj = f64::NEG_INFINITY;
        for &cv in &cands[..n_cands] {
            *work_ops += col_len as u64;
            let (sc, oi) = self.eval_scale_free_jump_score(lp, j, cv, goal);
            if sc > best_score + 1e-9 || ((sc - best_score).abs() <= 1e-9 && oi > best_obj + 1e-9) {
                best_v = cv;
                best_score = sc;
                best_obj = oi;
            }
        }
        (
            best_v,
            best_score,
            if best_obj.is_finite() { best_obj } else { 0.0 },
        )
    }

    pub(super) fn init_good_vars(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        goal: ObjStepGoal,
        work_ops: &mut u64,
        work_budget: u64,
    ) {
        self.good_vars.clear();
        self.good_pos.fill(usize::MAX);
        self.var_jump_score.fill(0.0);
        self.reset_cand_marks();
        let stamp = self.cand_stamp;
        self.cand_vars.clear();

        let num_viol = self.viol_rows.len();
        let max_init_rows = num_viol.min(1_024);
        for s in 0..max_init_rows {
            let r = if num_viol <= 1_024 {
                self.viol_rows[s]
            } else {
                let idx = (self.next_u64() as usize) % num_viol;
                self.viol_rows[idx]
            };
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let rlen = end - start;
            if rlen == 0 {
                continue;
            }
            let need_inc = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
            let limit = rlen.min(GOOD_VARS_ROW_FULL_CAP);
            for k in 0..limit {
                let pos = if rlen <= GOOD_VARS_ROW_FULL_CAP {
                    start + k
                } else {
                    start + ((self.next_u64() as usize) % rlen)
                };
                let c = lp.row_cols[pos];
                if self.cand_mark[c] != stamp && self.can_help_row(c, lp.row_vals[pos], need_inc) {
                    self.cand_mark[c] = stamp;
                    self.cand_vars.push(c);
                    if self.cand_vars.len() >= GOOD_VARS_INIT_CAP {
                        break;
                    }
                }
            }
            if self.cand_vars.len() >= GOOD_VARS_INIT_CAP {
                break;
            }
        }
        let n_init = self.cand_vars.len();
        for idx in 0..n_init {
            if *work_ops >= work_budget {
                break;
            }
            let j = self.cand_vars[idx];
            let (v, sc, oi) = self.best_feas_jump_for_var(lp, j, is_int[j], goal, work_ops);
            self.set_good_var(j, v, sc, oi);
        }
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
        for _attempt in 0..4 {
            let len = self.good_vars.len();
            if len == 0 {
                return None;
            }
            let probes = len.min(48);
            let mut best: Option<(u8, f64, f64, usize, f64)> = None;
            for k in 0..probes {
                let j = if len <= 48 {
                    self.good_vars[k]
                } else {
                    let idx = (self.next_u64() as usize) % len;
                    self.good_vars[idx]
                };
                let sc = self.var_jump_score[j];
                let v = self.var_jump_val[j];
                let oi = self.var_jump_obj[j];
                if sc <= 1e-9 || (v - self.x[j]).abs() <= 1e-12 {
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
            let (live_sc, _) = self.eval_scale_free_jump_score(lp, j, v, goal);
            *work_ops += ((lp.col_starts[j + 1] - lp.col_starts[j]) as u64).max(1);
            if live_sc > 1e-9 {
                return Some((j, v));
            }
            let (nv, nsc, noi) = self.best_feas_jump_for_var(lp, j, is_int[j], goal, work_ops);
            self.set_good_var(j, nv, nsc, noi);
            if nsc > 1e-9 && (nv - self.x[j]).abs() > 1e-12 {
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
        self.reset_cand_marks();
        let stamp = self.cand_stamp;
        self.cand_vars.clear();
        self.cand_mark[moved_j] = stamp;
        self.cand_vars.push(moved_j);

        let n_dirty = self.dirty_rows.len();
        for idx in 0..n_dirty {
            let r = self.dirty_rows[idx];
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let rlen = end - start;
            if rlen == 0 {
                continue;
            }
            let is_viol = self.viol_pos[r] != usize::MAX;
            let need_inc =
                is_viol && lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
            let limit = if rlen <= GOOD_VARS_ROW_FULL_CAP {
                rlen
            } else {
                64
            };
            for k in 0..limit {
                let pos = if rlen <= GOOD_VARS_ROW_FULL_CAP {
                    start + k
                } else {
                    start + ((self.next_u64() as usize) % rlen)
                };
                let c = lp.row_cols[pos];
                if self.cand_mark[c] != stamp
                    && !self.is_fixed(c)
                    && (self.good_pos[c] != usize::MAX
                        || (is_viol && self.can_help_row(c, lp.row_vals[pos], need_inc)))
                {
                    self.cand_mark[c] = stamp;
                    self.cand_vars.push(c);
                    if self.cand_vars.len() >= GOOD_VARS_MAX_NEIGHBORS {
                        break;
                    }
                }
            }
            if self.cand_vars.len() >= GOOD_VARS_MAX_NEIGHBORS {
                break;
            }
        }
        let cnt = self.cand_vars.len();
        for i in 0..cnt {
            let j = self.cand_vars[i];
            let (v, sc, oi) = self.best_feas_jump_for_var(lp, j, is_int[j], goal, work_ops);
            self.set_good_var(j, v, sc, oi);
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
        let cnt = self.cand_vars.len();
        for i in 0..cnt {
            let j = self.cand_vars[i];
            let (v, sc, oi) = self.best_feas_jump_for_var(lp, j, is_int[j], goal, work_ops);
            self.set_good_var(j, v, sc, oi);
        }
    }

    pub(super) fn bump_step_weights(&mut self) {
        for &r in &self.viol_rows {
            let nw = self.step_w[r] + 1.0;
            self.step_w[r] = nw;
            if nw > self.max_step_w {
                self.max_step_w = nw;
            }
        }
        if self.max_step_w > MAX_WEIGHT_BEFORE_DECAY {
            for w in &mut self.step_w {
                *w = (*w * 0.5).max(1e-6);
            }
            self.max_step_w *= 0.5;
        }
    }

    pub(super) fn select_fallback_kick(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        let num_viol = self.viol_rows.len();
        if num_viol == 0 {
            return None;
        }
        let r_idx = (self.next_u64() as usize) % num_viol;
        let r = self.viol_rows[r_idx];
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let rlen = end - start;
        if rlen == 0 {
            return None;
        }
        let need_increase = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
        let target_bound = if need_increase {
            lp.row_lhs[r]
        } else {
            lp.row_rhs[r]
        };
        let gap = target_bound - self.act[r];
        let scan_len = rlen.min(512);
        let offset = (self.next_u64() as usize) % rlen;
        *work_ops += scan_len as u64;
        for k in 0..scan_len {
            let pos = start + ((offset + k) % rlen);
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if !self.can_help_row(j, a, need_increase) {
                continue;
            }
            let lb = self.col_lb[j];
            let ub = self.col_ub[j];
            let raw_target = self.x[j] + gap / a;
            let mut new_val = clamp_to_bounds(raw_target, lb, ub);
            if is_int[j] {
                new_val = if raw_target > self.x[j] {
                    clamp_to_bounds(raw_target.ceil(), lb, ub)
                } else {
                    clamp_to_bounds(raw_target.floor(), lb, ub)
                };
            }
            if (new_val - self.x[j]).abs() > 1e-12 {
                return Some((j, new_val));
            }
        }
        None
    }

    pub(super) fn collect_candidates(
        &mut self,
        lp: &LpProblem,
        use_step_w: bool,
        work_ops: &mut u64,
    ) {
        self.reset_cand_marks();
        let stamp = self.cand_stamp;
        self.cand_vars.clear();

        let num_viol = self.viol_rows.len();
        if num_viol == 0 {
            return;
        }
        let max_cands = self.max_cand_vars;
        let scan_count = num_viol.min(MAX_SCAN_ROWS_BASE);
        let priority_slots = if num_viol > MAX_SCAN_ROWS_BASE { 8 } else { 0 };

        for s in 0..scan_count {
            let r = if num_viol <= MAX_SCAN_ROWS_BASE {
                self.viol_rows[s]
            } else if s < priority_slots {
                let idx0 = (self.next_u64() as usize) % num_viol;
                let mut best_r = self.viol_rows[idx0];
                let mut best_w = if use_step_w {
                    self.step_w[best_r]
                } else {
                    self.row_w[best_r] * self.row_scale[best_r]
                };
                for _ in 0..3 {
                    let idx_c = (self.next_u64() as usize) % num_viol;
                    let cand_r = self.viol_rows[idx_c];
                    let cand_w = if use_step_w {
                        self.step_w[cand_r]
                    } else {
                        self.row_w[cand_r] * self.row_scale[cand_r]
                    };
                    if cand_w > best_w {
                        best_w = cand_w;
                        best_r = cand_r;
                    }
                }
                best_r
            } else {
                let idx = (self.next_u64() as usize) % num_viol;
                self.viol_rows[idx]
            };
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let rlen = end - start;
            if rlen == 0 {
                continue;
            }
            let need_increase = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
            let probes = rlen.min(MAX_ROW_SAMPLE);
            *work_ops += probes as u64;
            for k in 0..probes {
                let pos = if rlen <= MAX_ROW_SAMPLE {
                    start + k
                } else {
                    start + ((self.next_u64() as usize) % rlen)
                };
                let c = lp.row_cols[pos];
                if self.cand_mark[c] != stamp
                    && self.can_help_row(c, lp.row_vals[pos], need_increase)
                {
                    self.cand_mark[c] = stamp;
                    self.cand_vars.push(c);
                    if self.cand_vars.len() >= max_cands {
                        return;
                    }
                }
            }
        }
    }

    pub(super) fn select_escape_move(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        step: u64,
        last_moved: &[u64],
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        let num_viol = self.viol_rows.len();
        if num_viol == 0 {
            return None;
        }
        let max_tries = num_viol.min(32);
        let start_r_idx = (self.next_u64() as usize) % num_viol;
        for attempt in 0..max_tries {
            let r = self.viol_rows[(start_r_idx + attempt) % num_viol];
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let rlen = end - start;
            if rlen == 0 {
                continue;
            }
            let need_increase = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
            let target_bound = if need_increase {
                lp.row_lhs[r]
            } else {
                lp.row_rhs[r]
            };
            let gap = target_bound - self.act[r];
            let mut best: Option<(u8, u64, usize, f64)> = None;
            let checks = rlen.min(64);
            *work_ops += checks as u64;
            for k in 0..checks {
                let pos = if rlen <= 64 {
                    start + k
                } else {
                    start + ((self.next_u64() as usize) % rlen)
                };
                let j = lp.row_cols[pos];
                let a = lp.row_vals[pos];
                if !self.can_help_row(j, a, need_increase) {
                    continue;
                }
                let (lb, ub) = (self.col_lb[j], self.col_ub[j]);
                let raw_target = self.x[j] + gap / a;
                let mut new_val = clamp_to_bounds(raw_target, lb, ub);
                if is_int[j] {
                    new_val = if raw_target > self.x[j] {
                        clamp_to_bounds(raw_target.ceil(), lb, ub)
                    } else {
                        clamp_to_bounds(raw_target.floor(), lb, ub)
                    };
                }
                if (new_val - self.x[j]).abs() <= 1e-12 {
                    continue;
                }
                let tabu_pen = u8::from(step.saturating_sub(last_moved[j]) <= 3);
                let better = best.is_none_or(|(bt, bl, _, _)| {
                    tabu_pen < bt || (tabu_pen == bt && last_moved[j] < bl)
                });
                if better {
                    best = Some((tabu_pen, last_moved[j], j, new_val));
                }
            }
            if let Some((_, _, j, v)) = best {
                return Some((j, v));
            }
        }
        None
    }
}
