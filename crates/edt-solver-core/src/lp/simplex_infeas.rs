//! Blocked infeasible-row tracker and DSE leaving-row selection for Dual Simplex.

const BLOCK_SHIFT: usize = 6;
const BLOCK_SIZE: usize = 1 << BLOCK_SHIFT;
#[cfg(test)]
pub(super) const FLAT_THRESHOLD: usize = 128;
#[cfg(not(test))]
const FLAT_THRESHOLD: usize = 128;

#[derive(Debug, Clone, Copy)]
pub(in crate::lp) struct LeavingRowChoice {
    pub(in crate::lp) row_p: usize,
    pub(in crate::lp) leaving_sign: f64,
    pub(in crate::lp) violation: f64,
}

pub(in crate::lp) struct BasicPricingView<'a> {
    pub(in crate::lp) x_basic: &'a [f64],
    pub(in crate::lp) basic_lb: &'a [f64],
    pub(in crate::lp) basic_ub: &'a [f64],
    pub(in crate::lp) dse_weights: &'a [f64],
    pub(in crate::lp) basic_vars: &'a [usize],
    pub(in crate::lp) p_tol: f64,
}

#[derive(Debug, Clone)]
pub(in crate::lp) struct InfeasRowTracker {
    #[cfg(test)]
    pub(super) rows: Vec<usize>,
    #[cfg(not(test))]
    rows: Vec<usize>,
    pos: Vec<u32>,
    block_max: Vec<f64>,
    block_arg: Vec<u32>,
    block_dirty: Vec<u8>,
    all_dirty: bool,
}

impl InfeasRowTracker {
    #[must_use]
    pub(in crate::lp) fn new(num_rows: usize) -> Self {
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
    pub(in crate::lp) fn prepare_batch_update(&mut self, batch_len: usize) {
        if self.rows.len() <= FLAT_THRESHOLD || batch_len.saturating_mul(4) >= self.rows.len() {
            self.all_dirty = true;
        }
    }

    #[inline]
    pub(in crate::lp) fn mark_all_dirty(&mut self) {
        self.all_dirty = true;
    }

    pub(in crate::lp) fn rebuild(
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
    pub(in crate::lp) fn on_row_updated(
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

    pub(in crate::lp) fn select(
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
        let (mut best_p, mut best_sign, mut best_viol, mut best_score) =
            (None::<usize>, 0.0_f64, 0.0_f64, 0.0_f64);
        let p_tol = view.p_tol;
        let mut idx = 0usize;
        while idx < self.rows.len() {
            let row_p = self.rows[idx];
            let Some((viol, sign)) = row_violation(
                view.x_basic[row_p],
                view.basic_lb[row_p],
                view.basic_ub[row_p],
                p_tol,
            ) else {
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

    fn refresh_block(&mut self, b: usize, view: &BasicPricingView<'_>) {
        let start = b << BLOCK_SHIFT;
        let end = (start + BLOCK_SIZE).min(self.rows.len());
        let mut mx = 0.0_f64;
        let mut arg = u32::MAX;
        for &row_p in &self.rows[start..end] {
            if let Some((viol, _)) = row_violation(
                view.x_basic[row_p],
                view.basic_lb[row_p],
                view.basic_ub[row_p],
                view.p_tol,
            ) {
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

    fn select_blocked(&mut self, view: &BasicPricingView<'_>) -> Option<LeavingRowChoice> {
        let nb = self.rows.len().div_ceil(BLOCK_SIZE);
        if self.block_max.len() != nb {
            self.sync_block_len();
            self.all_dirty = true;
        }
        let recompute_all = self.all_dirty;
        self.all_dirty = false;

        let mut best_score = 0.0_f64;
        let mut best_p = usize::MAX;
        for b in 0..nb {
            if recompute_all || self.block_dirty[b] != 0 {
                self.refresh_block(b, view);
            }
            let arg = self.block_arg[b];
            if arg != u32::MAX {
                let (bm, bp) = (self.block_max[b], arg as usize);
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
        row_violation(
            view.x_basic[best_p],
            view.basic_lb[best_p],
            view.basic_ub[best_p],
            view.p_tol,
        )
        .map(|(violation, leaving_sign)| LeavingRowChoice {
            row_p: best_p,
            leaving_sign,
            violation,
        })
    }
}

#[inline]
pub(super) fn row_violation(x_val: f64, lb_v: f64, ub_v: f64, p_tol: f64) -> Option<(f64, f64)> {
    if x_val < lb_v - p_tol {
        Some((lb_v - x_val, -1.0))
    } else if x_val > ub_v + p_tol {
        Some((x_val - ub_v, 1.0))
    } else {
        None
    }
}
