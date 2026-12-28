const BLOCK_SHIFT: usize = 6;
const BLOCK_SIZE: usize = 1 << BLOCK_SHIFT;
const FLAT_THRESHOLD: usize = 128;

#[derive(Debug, Clone, Copy)]
pub(super) struct LeavingRowChoice {
    pub(super) row_p: usize,
    pub(super) leaving_sign: f64,
    pub(super) violation: f64,
}

pub(super) struct BasicPricingView<'a> {
    pub(super) x_basic: &'a [f64],
    pub(super) basic_lb: &'a [f64],
    pub(super) basic_ub: &'a [f64],
    pub(super) dse_weights: &'a [f64],
    pub(super) basic_vars: &'a [usize],
    pub(super) p_tol: f64,
}

#[derive(Debug, Clone)]
pub(super) struct InfeasRowTracker {
    rows: Vec<usize>,
    pos: Vec<u32>,
    block_max: Vec<f64>,
    block_arg: Vec<u32>,
    block_dirty: Vec<u8>,
    all_dirty: bool,
}

impl InfeasRowTracker {
    #[must_use]
    pub(super) fn new(num_rows: usize) -> Self {
        Self {
            rows: Vec::new(),
            pos: vec![u32::MAX; num_rows],
            block_max: Vec::new(),
            block_arg: Vec::new(),
            block_dirty: Vec::new(),
            all_dirty: true,
        }
    }

    #[inline]
    pub(super) fn prepare_batch_update(&mut self, batch_len: usize) {
        if self.rows.len() <= FLAT_THRESHOLD || batch_len.saturating_mul(4) >= self.rows.len() {
            self.all_dirty = true;
        }
    }

    #[inline]
    pub(super) fn mark_all_dirty(&mut self) {
        self.all_dirty = true;
    }

    pub(super) fn rebuild(
        &mut self,
        x_basic: &[f64],
        basic_lb: &[f64],
        basic_ub: &[f64],
        p_tol: f64,
    ) {
        self.rows.clear();
        self.pos.fill(u32::MAX);
        for p in 0..x_basic.len() {
            let x = x_basic[p];
            if x < basic_lb[p] - p_tol || x > basic_ub[p] + p_tol {
                let idx = self.rows.len();
                self.pos[p] = idx as u32;
                self.rows.push(p);
            }
        }
        self.sync_block_len();
        self.all_dirty = true;
    }

    #[inline]
    pub(super) fn on_row_updated(
        &mut self,
        p: usize,
        x_val: f64,
        lb_v: f64,
        ub_v: f64,
        p_tol: f64,
    ) {
        let is_infeas = x_val < lb_v - p_tol || x_val > ub_v + p_tol;
        let cur_pos = self.pos[p];
        if cur_pos == u32::MAX {
            if is_infeas {
                let idx = self.rows.len();
                self.pos[p] = idx as u32;
                self.rows.push(p);
                if !self.all_dirty {
                    let b = idx >> BLOCK_SHIFT;
                    if b >= self.block_dirty.len() {
                        self.block_max.resize(b + 1, 0.0);
                        self.block_arg.resize(b + 1, u32::MAX);
                        self.block_dirty.resize(b + 1, 1);
                    } else {
                        self.block_dirty[b] = 1;
                    }
                }
            }
            return;
        }

        let idx = cur_pos as usize;
        if !is_infeas {
            self.remove_at(idx);
        } else if !self.all_dirty {
            let b = idx >> BLOCK_SHIFT;
            if b < self.block_dirty.len() {
                self.block_dirty[b] = 1;
            } else {
                self.all_dirty = true;
            }
        }
    }

    #[inline]
    fn remove_at(&mut self, idx: usize) {
        let p = self.rows[idx];
        self.pos[p] = u32::MAX;
        let last_idx = self.rows.len() - 1;
        if idx != last_idx {
            let moved = self.rows[last_idx];
            self.rows[idx] = moved;
            self.pos[moved] = idx as u32;
        }
        self.rows.pop();
        if !self.all_dirty {
            let b_idx = idx >> BLOCK_SHIFT;
            let b_last = last_idx >> BLOCK_SHIFT;
            if b_idx < self.block_dirty.len() {
                self.block_dirty[b_idx] = 1;
            }
            if b_last < self.block_dirty.len() {
                self.block_dirty[b_last] = 1;
            }
            let nb = self.rows.len().div_ceil(BLOCK_SIZE);
            self.block_max.truncate(nb);
            self.block_arg.truncate(nb);
            self.block_dirty.truncate(nb);
        }
    }

    fn sync_block_len(&mut self) {
        let nb = self.rows.len().div_ceil(BLOCK_SIZE);
        self.block_max.resize(nb, 0.0);
        self.block_arg.resize(nb, u32::MAX);
        self.block_dirty.resize(nb, 1);
    }

    pub(super) fn select(
        &mut self,
        bland: bool,
        view: &BasicPricingView<'_>,
    ) -> Option<LeavingRowChoice> {
        if self.rows.is_empty() {
            return None;
        }
        if bland || self.rows.len() <= FLAT_THRESHOLD {
            self.all_dirty = true;
            return self.select_flat(bland, view);
        }
        self.select_blocked(view)
    }

    fn select_flat(
        &mut self,
        bland: bool,
        view: &BasicPricingView<'_>,
    ) -> Option<LeavingRowChoice> {
        let mut best_p: Option<usize> = None;
        let mut best_sign = 0.0_f64;
        let mut best_viol = 0.0_f64;
        let mut best_score = 0.0_f64;
        let p_tol = view.p_tol;

        let mut idx = 0usize;
        while idx < self.rows.len() {
            let row_p = self.rows[idx];
            let x_val = view.x_basic[row_p];
            let lb_v = view.basic_lb[row_p];
            let ub_v = view.basic_ub[row_p];
            let (viol, sign) = if x_val < lb_v - p_tol {
                (lb_v - x_val, -1.0)
            } else if x_val > ub_v + p_tol {
                (x_val - ub_v, 1.0)
            } else {
                self.remove_at(idx);
                continue;
            };
            let score = (viol * viol) / view.dse_weights[row_p].max(1e-4);
            let better = if bland {
                best_p.is_none_or(|bp| view.basic_vars[row_p] < view.basic_vars[bp])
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
        best_p.map(|row_p| LeavingRowChoice {
            row_p,
            leaving_sign: best_sign,
            violation: best_viol,
        })
    }

    fn select_blocked(&mut self, view: &BasicPricingView<'_>) -> Option<LeavingRowChoice> {
        let len = self.rows.len();
        let nb = len.div_ceil(BLOCK_SIZE);
        if self.block_max.len() != nb {
            self.sync_block_len();
            self.all_dirty = true;
        }
        let recompute_all = self.all_dirty;
        self.all_dirty = false;

        let rows = &self.rows;
        let p_tol = view.p_tol;
        let mut best_score = 0.0_f64;
        let mut best_p = usize::MAX;

        for b in 0..nb {
            if recompute_all || self.block_dirty[b] != 0 {
                let start = b << BLOCK_SHIFT;
                let end = (start + BLOCK_SIZE).min(len);
                let mut mx = 0.0_f64;
                let mut arg = u32::MAX;
                for &row_p in &rows[start..end] {
                    let x_val = view.x_basic[row_p];
                    let lb_v = view.basic_lb[row_p];
                    let ub_v = view.basic_ub[row_p];
                    let viol = if x_val < lb_v - p_tol {
                        lb_v - x_val
                    } else if x_val > ub_v + p_tol {
                        x_val - ub_v
                    } else {
                        0.0
                    };
                    if viol > 0.0 {
                        let score = (viol * viol) / view.dse_weights[row_p].max(1e-4);
                        if arg == u32::MAX
                            || score > mx
                            || (score.total_cmp(&mx).is_eq() && (row_p as u32) < arg)
                        {
                            mx = score;
                            arg = row_p as u32;
                        }
                    }
                }
                self.block_max[b] = mx;
                self.block_arg[b] = arg;
                self.block_dirty[b] = 0;
            }
            let arg = self.block_arg[b];
            if arg != u32::MAX {
                let bm = self.block_max[b];
                let bp = arg as usize;
                if best_p == usize::MAX
                    || bm > best_score
                    || (bm.total_cmp(&best_score).is_eq() && bp < best_p)
                {
                    best_score = bm;
                    best_p = bp;
                }
            }
        }

        if best_p == usize::MAX {
            self.rows.clear();
            self.pos.fill(u32::MAX);
            self.block_max.clear();
            self.block_arg.clear();
            self.block_dirty.clear();
            return None;
        }

        let x_val = view.x_basic[best_p];
        let lb_v = view.basic_lb[best_p];
        let ub_v = view.basic_ub[best_p];
        if x_val < lb_v - p_tol {
            Some(LeavingRowChoice {
                row_p: best_p,
                leaving_sign: -1.0,
                violation: lb_v - x_val,
            })
        } else if x_val > ub_v + p_tol {
            Some(LeavingRowChoice {
                row_p: best_p,
                leaving_sign: 1.0,
                violation: x_val - ub_v,
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_select(
        x_basic: &[f64],
        basic_lb: &[f64],
        basic_ub: &[f64],
        dse_weights: &[f64],
        p_tol: f64,
    ) -> Option<(usize, f64, f64)> {
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for p in 0..x_basic.len() {
            let x = x_basic[p];
            let (viol, sign) = if x < basic_lb[p] - p_tol {
                (basic_lb[p] - x, -1.0)
            } else if x > basic_ub[p] + p_tol {
                (x - basic_ub[p], 1.0)
            } else {
                continue;
            };
            let score = (viol * viol) / dse_weights[p].max(1e-4);
            if best
                .is_none_or(|(bp, _, _, bs)| score > bs || (score.total_cmp(&bs).is_eq() && p < bp))
            {
                best = Some((p, sign, viol, score));
            }
        }
        best.map(|(p, s, v, _)| (p, s, v))
    }

    #[test]
    fn blocked_tracker_matches_bruteforce_across_sparse_and_dense_updates() {
        let m = 400;
        let p_tol = 1e-7;
        let mut x_basic = vec![0.0; m];
        let basic_lb = vec![0.0; m];
        let basic_ub = vec![10.0; m];
        let mut dse_weights = vec![1.0; m];
        let basic_vars: Vec<usize> = (0..m).collect();

        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for p in 0..m {
            let r = next_u64() % 10;
            x_basic[p] = if r < 4 {
                -0.01 * ((next_u64() % 100) as f64 + 1.0)
            } else if r < 8 {
                10.0 + 0.01 * ((next_u64() % 100) as f64 + 1.0)
            } else {
                5.0
            };
            dse_weights[p] = 0.25 + ((next_u64() % 40) as f64) * 0.1;
        }

        let mut tracker = InfeasRowTracker::new(m);
        tracker.rebuild(&x_basic, &basic_lb, &basic_ub, p_tol);

        for step in 0..100 {
            let view = BasicPricingView {
                x_basic: &x_basic,
                basic_lb: &basic_lb,
                basic_ub: &basic_ub,
                dse_weights: &dse_weights,
                basic_vars: &basic_vars,
                p_tol,
            };
            let got = tracker.select(false, &view);
            let want = brute_select(&x_basic, &basic_lb, &basic_ub, &dse_weights, p_tol);
            assert_eq!(got.map(|c| c.row_p), want.map(|t| t.0), "step {step} row");
            if let (Some(g), Some((_, ws, wv))) = (got, want) {
                assert_eq!(g.leaving_sign.to_bits(), ws.to_bits());
                assert!((g.violation - wv).abs() < 1e-12);
            }

            if step == 40 {
                tracker.prepare_batch_update(350);
                for p in 50..m {
                    x_basic[p] = 5.0;
                    tracker.on_row_updated(p, x_basic[p], basic_lb[p], basic_ub[p], p_tol);
                }
                assert!(tracker.rows.len() <= FLAT_THRESHOLD);
                continue;
            }
            if step == 60 {
                tracker.prepare_batch_update(220);
                for p in 80..300 {
                    x_basic[p] = -0.25;
                    tracker.on_row_updated(p, x_basic[p], basic_lb[p], basic_ub[p], p_tol);
                }
                assert!(tracker.rows.len() > FLAT_THRESHOLD);
                continue;
            }

            let batch = if step % 15 == 0 { 160 } else { 7 };
            tracker.prepare_batch_update(batch);
            for _ in 0..batch {
                let p = (next_u64() as usize) % m;
                let mode = next_u64() % 3;
                x_basic[p] = match mode {
                    0 => 5.0,
                    1 => -0.05 * ((next_u64() % 50) as f64 + 1.0),
                    _ => 10.0 + 0.05 * ((next_u64() % 50) as f64 + 1.0),
                };
                dse_weights[p] = 0.1 + ((next_u64() % 20) as f64) * 0.2;
                tracker.on_row_updated(p, x_basic[p], basic_lb[p], basic_ub[p], p_tol);
            }
        }
    }

    #[test]
    fn blocked_tracker_selects_zero_score_infeasible_row() {
        let m = FLAT_THRESHOLD + 32;
        let p_tol = 1e-7;
        let x_basic = vec![-1e-6; m];
        let basic_lb = vec![0.0; m];
        let basic_ub = vec![1.0; m];
        let dse_weights = vec![f64::INFINITY; m];
        let basic_vars: Vec<usize> = (0..m).collect();

        let mut tracker = InfeasRowTracker::new(m);
        tracker.rebuild(&x_basic, &basic_lb, &basic_ub, p_tol);
        let view = BasicPricingView {
            x_basic: &x_basic,
            basic_lb: &basic_lb,
            basic_ub: &basic_ub,
            dse_weights: &dse_weights,
            basic_vars: &basic_vars,
            p_tol,
        };
        let got = tracker.select(false, &view);
        assert!(got.is_some());
        if let Some(choice) = got {
            assert_eq!(choice.row_p, 0);
            assert_eq!(choice.leaving_sign.to_bits(), (-1.0_f64).to_bits());
        }
    }
}
