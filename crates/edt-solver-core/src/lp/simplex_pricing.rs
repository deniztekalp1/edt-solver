//! Dual Simplex leaving-row tracker, adaptive CSR pivot-row pricing, Harris/BFRT ratio test,
//! and LTSSF triangular crash basis construction.

use std::cmp::Ordering;

use crate::lp::dual_simplex::{DualSimplexSolver, PIVOT_TOL};
use crate::lp::model::ScaledLpModel;
use crate::lp::{VarStatus, default_nonbasic_status};

// ---------------------------------------------------------------------------
// Blocked infeasible-row tracker and DSE leaving-row selection
// ---------------------------------------------------------------------------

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
fn row_violation(x_val: f64, lb_v: f64, ub_v: f64, p_tol: f64) -> Option<(f64, f64)> {
    if x_val < lb_v - p_tol {
        Some((lb_v - x_val, -1.0))
    } else if x_val > ub_v + p_tol {
        Some((x_val - ub_v, 1.0))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Move direction, Harris two-pass ratio test, and BFRT
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i8)]
pub(super) enum MoveDir {
    Blocked = 0,
    Increase = 1,
    Decrease = -1,
    Free = 2,
}

impl MoveDir {
    #[inline]
    #[must_use]
    pub(super) const fn from_status(st: VarStatus) -> Self {
        match st {
            VarStatus::AT_LOWER => Self::Increase,
            VarStatus::AT_UPPER => Self::Decrease,
            VarStatus::ZERO => Self::Free,
            _ => Self::Blocked,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_active(self) -> bool {
        !matches!(self, Self::Blocked)
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }

    #[inline]
    #[must_use]
    pub(super) const fn code(self) -> i8 {
        self as i8
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RatioTestChoice {
    pub(super) entering_var: usize,
    pub(super) alpha_pq: f64,
    pub(super) has_flips: bool,
}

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

// ---------------------------------------------------------------------------
// LTSSF triangular crash basis helpers
// ---------------------------------------------------------------------------

const MAX_CRASH_COL_LEN: usize = 32;
const CRASH_ZERO_TOL: f64 = 1e-12;
const MIN_PIVOT_COL_MAX: f64 = 1e-9;
const PIVOT_REL_TOL: f64 = 0.1;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CrashPriority {
    Free,
    ZeroCost,
    BoundedCost,
}

#[derive(Clone, Copy)]
struct CrashCandidate {
    priority: CrashPriority,
    col_len: usize,
    abs_cost: f64,
    col: usize,
}

fn select_ltssf_pivot_row(
    col_rows: &[usize],
    col_vals: &[f64],
    is_eq_row: &[bool],
    row_deg: &[usize],
    priority: CrashPriority,
    piv_thresh: f64,
) -> Option<usize> {
    let mut best: Option<(usize, usize, f64)> = None;
    for (&r, &v) in col_rows.iter().zip(col_vals.iter()) {
        if !is_eq_row[r] && priority != CrashPriority::Free {
            continue;
        }
        let a = v.abs();
        if a < piv_thresh {
            continue;
        }
        let deg = row_deg[r];
        let better = best.is_none_or(|(br, bdeg, ba)| match deg.cmp(&bdeg) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => match a.total_cmp(&ba) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => r < br,
            },
        });
        if better {
            best = Some((r, deg, a));
        }
    }
    best.map(|(r, _, _)| r)
}

fn deactivate_blocked_cols(
    model: &ScaledLpModel,
    pivot_row: usize,
    col_active: &mut [bool],
    row_deg: &mut [usize],
) {
    let (row_starts, row_cols, row_vals) = (model.row_starts(), model.row_cols(), model.row_vals());
    let (col_starts, col_rows, col_vals) = (model.col_starts(), model.col_rows(), model.col_vals());
    for rpos in row_starts[pivot_row]..row_starts[pivot_row + 1] {
        if row_vals[rpos].abs() <= CRASH_ZERO_TOL {
            continue;
        }
        let k = row_cols[rpos] as usize;
        if !col_active[k] {
            continue;
        }
        col_active[k] = false;
        for cpos in col_starts[k]..col_starts[k + 1] {
            if col_vals[cpos].abs() > CRASH_ZERO_TOL {
                row_deg[col_rows[cpos]] = row_deg[col_rows[cpos]].saturating_sub(1);
            }
        }
    }
}

#[inline]
fn is_fixed_bounds(l: f64, u: f64) -> bool {
    l.is_finite() && u.is_finite() && (u - l).abs() <= CRASH_ZERO_TOL
}

// ---------------------------------------------------------------------------
// DualSimplexSolver pricing, ratio test, DSE update, and crash methods
// ---------------------------------------------------------------------------

impl DualSimplexSolver {
    pub(super) fn rebuild_infeas_rows(&mut self) {
        let p_tol = self.meta.config.primal_tol;
        for p in 0..self.model.num_rows() {
            debug_assert_eq!(
                self.basis.basic_lb[p].to_bits(),
                self.bc.lb[self.basis.basic_vars[p]].to_bits()
            );
            debug_assert_eq!(
                self.basis.basic_ub[p].to_bits(),
                self.bc.ub[self.basis.basic_vars[p]].to_bits()
            );
        }
        self.infeas.rebuild(
            &self.basis.x_basic,
            &self.basis.basic_lb,
            &self.basis.basic_ub,
            p_tol,
        );
    }

    #[inline]
    pub(super) fn track_infeas_row(&mut self, p: usize) {
        let p_tol = self.meta.config.primal_tol;
        self.infeas.on_row_updated(
            p,
            self.basis.x_basic[p],
            self.basis.basic_lb[p],
            self.basis.basic_ub[p],
            p_tol,
        );
    }

    pub(super) fn select_leaving_row(&mut self, bland: bool) -> Option<LeavingRowChoice> {
        let view = BasicPricingView {
            x_basic: &self.basis.x_basic,
            basic_lb: &self.basis.basic_lb,
            basic_ub: &self.basis.basic_ub,
            dse_weights: &self.basis.dse_weights,
            basic_vars: &self.basis.basic_vars,
            p_tol: self.meta.config.primal_tol,
        };
        self.infeas.select(bland, &view)
    }

    pub(super) fn compute_pivot_row(&mut self) {
        self.pricing.row_alpha_idx.clear();
        if self.sift.active {
            self.compute_pivot_row_sifted();
            return;
        }

        let n = self.model.num_cols();
        let (row_starts, row_cols, row_vals) = (
            self.model.row_starts(),
            self.model.row_cols(),
            self.model.row_vals(),
        );
        let est_work: usize = self
            .ftran
            .rho
            .indices
            .iter()
            .map(|&r| row_starts[r + 1] - row_starts[r])
            .sum();

        if n > 0 && est_work.saturating_mul(3) >= n {
            self.meta.solve_telemetry.pricing_dense_pivots = self
                .meta
                .solve_telemetry
                .pricing_dense_pivots
                .saturating_add(1);
            self.compute_pivot_row_dense();
            return;
        }
        self.meta.solve_telemetry.pricing_sparse_pivots = self
            .meta
            .solve_telemetry
            .pricing_sparse_pivots
            .saturating_add(1);

        self.pricing.row_alpha_stamp = self.pricing.row_alpha_stamp.wrapping_add(1);
        if self.pricing.row_alpha_stamp == 0 {
            self.pricing.row_alpha_mark.fill(0);
            self.pricing.row_alpha_stamp = 1;
        }
        let stamp = self.pricing.row_alpha_stamp;

        for (&r, &rho_r) in self
            .ftran
            .rho
            .indices
            .iter()
            .zip(self.ftran.rho.values.iter())
        {
            let (start, end) = (row_starts[r], row_starts[r + 1]);
            for (&c_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                let c = c_u32 as usize;
                debug_assert_eq!(
                    self.basis.move_dir[c],
                    MoveDir::from_status(self.basis.var_status[c])
                );
                if !self.basis.move_dir[c].is_active() {
                    continue;
                }
                let contrib = rho_r * val;
                if self.pricing.row_alpha_mark[c] == stamp {
                    self.pricing.row_alpha_vals[c] += contrib;
                } else {
                    self.pricing.row_alpha_mark[c] = stamp;
                    self.pricing.row_alpha_vals[c] = contrib;
                    self.pricing.row_alpha_idx.push(c);
                }
            }

            let logical = n + r;
            debug_assert_eq!(
                self.basis.move_dir[logical],
                MoveDir::from_status(self.basis.var_status[logical])
            );
            if self.basis.move_dir[logical].is_active() {
                self.pricing.row_alpha_mark[logical] = stamp;
                self.pricing.row_alpha_vals[logical] = -rho_r;
                self.pricing.row_alpha_idx.push(logical);
            }
        }
    }

    fn compute_pivot_row_dense(&mut self) {
        let n = self.model.num_cols();
        let (row_starts, row_cols, row_vals) = (
            self.model.row_starts(),
            self.model.row_cols(),
            self.model.row_vals(),
        );
        let alpha_vals = &mut self.pricing.row_alpha_vals[..n];
        alpha_vals.fill(0.0);
        for (&r, &rho_r) in self
            .ftran
            .rho
            .indices
            .iter()
            .zip(self.ftran.rho.values.iter())
        {
            let (start, end) = (row_starts[r], row_starts[r + 1]);
            for (&c_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                alpha_vals[c_u32 as usize] += rho_r * val;
            }
        }
        let move_dir = &self.basis.move_dir[..n];
        let mut c = 0usize;
        while c + 8 <= n {
            let block = &alpha_vals[c..c + 8];
            if block.iter().any(|&v| v != 0.0) {
                let mv = &move_dir[c..c + 8];
                for off in 0..8 {
                    let col = c + off;
                    debug_assert_eq!(mv[off], MoveDir::from_status(self.basis.var_status[col]));
                    if mv[off].is_active() && block[off] != 0.0 {
                        self.pricing.row_alpha_idx.push(col);
                    }
                }
            }
            c += 8;
        }
        for col in c..n {
            debug_assert_eq!(
                move_dir[col],
                MoveDir::from_status(self.basis.var_status[col])
            );
            if move_dir[col].is_active() && alpha_vals[col] != 0.0 {
                self.pricing.row_alpha_idx.push(col);
            }
        }
        for (&r, &rho_r) in self
            .ftran
            .rho
            .indices
            .iter()
            .zip(self.ftran.rho.values.iter())
        {
            let logical = n + r;
            debug_assert_eq!(
                self.basis.move_dir[logical],
                MoveDir::from_status(self.basis.var_status[logical])
            );
            if self.basis.move_dir[logical].is_active() {
                self.pricing.row_alpha_vals[logical] = -rho_r;
                self.pricing.row_alpha_idx.push(logical);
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
            .prefer_joint_dense_ftran(col_len, self.ftran.rho.len())
        {
            if var < n {
                let (col_starts, col_rows, col_vals) = (
                    self.model.col_starts(),
                    self.model.col_rows(),
                    self.model.col_vals(),
                );
                self.ftran.col_entries.clear();
                for pos in col_starts[var]..col_starts[var + 1] {
                    self.ftran.col_entries.push((col_rows[pos], col_vals[pos]));
                }
                return Some(self.factor.ftran_col_and_tau_dense_save_spike(
                    &self.ftran.col_entries,
                    &self.ftran.rho.indices,
                    &self.ftran.rho.values,
                    &mut self.ftran.alpha_q,
                    &mut self.ftran.tau_at_alpha,
                ));
            }
            let col_entries = [(var - n, -1.0)];
            return Some(self.factor.ftran_col_and_tau_dense_save_spike(
                &col_entries,
                &self.ftran.rho.indices,
                &self.ftran.rho.values,
                &mut self.ftran.alpha_q,
                &mut self.ftran.tau_at_alpha,
            ));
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
        let p_tol = self.meta.config.primal_tol;
        self.infeas.prepare_batch_update(self.ftran.alpha_q.len());
        if !tau_aligned {
            for (&i, &v) in self
                .ftran
                .tau
                .indices
                .iter()
                .zip(self.ftran.tau.values.iter())
            {
                self.ftran.tau_dense[i] = v;
            }
        }
        for (pos, (&idx, &a_i)) in self
            .ftran
            .alpha_q
            .indices
            .iter()
            .zip(self.ftran.alpha_q.values.iter())
            .enumerate()
        {
            if idx == p {
                continue;
            }
            let t_i = if tau_aligned {
                self.ftran.tau_at_alpha[pos]
            } else {
                self.ftran.tau_dense[idx]
            };
            let x_new = self.basis.x_basic[idx] - a_i * delta_xq;
            self.basis.x_basic[idx] = x_new;
            let r = a_i * inv_piv;
            self.basis.dse_weights[idx] =
                (self.basis.dse_weights[idx] - 2.0 * r * t_i + r * r * rho_norm_sq).max(1e-4);
            self.infeas.on_row_updated(
                idx,
                x_new,
                self.basis.basic_lb[idx],
                self.basis.basic_ub[idx],
                p_tol,
            );
        }
        if !tau_aligned {
            for &i in &self.ftran.tau.indices {
                self.ftran.tau_dense[i] = 0.0;
            }
        }
    }

    fn collect_ratio_candidates(&mut self, leaving_sign: f64, d_tol: f64) -> (usize, f64, bool) {
        let cnt = self.pricing.row_alpha_idx.len();
        if self.pricing.candidates.len() < cnt {
            self.pricing.candidates.resize(cnt, RatioCandidate::ZERO);
        }
        let move_dir = &self.basis.move_dir;
        let row_vals = &self.pricing.row_alpha_vals;
        let rc = &self.basis.reduced_costs;
        let cands = &mut self.pricing.candidates;

        let mut nc = 0usize;
        let mut has_free = false;
        for &j in &self.pricing.row_alpha_idx {
            let mv = move_dir[j];
            let is_free = mv.is_free();
            let mv_f = f64::from(mv.code());
            let aa = if is_free {
                row_vals[j].abs()
            } else {
                (leaving_sign * mv_f) * row_vals[j]
            };
            let dj_eff = if is_free { 0.0 } else { mv_f * rc[j] };
            let keep = u8::from(mv.is_active()) & u8::from(aa > PIVOT_TOL);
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
            let dj_pos = cand.ratio.max(0.0);
            let ratio = dj_pos / cand.abs_alpha;
            cand.ratio = ratio;
            if ratio < theta0 {
                let harris = (dj_pos + d_tol) / cand.abs_alpha;
                if harris < theta0 {
                    theta0 = harris;
                }
            }
        }
        (nc, theta0, has_free)
    }

    pub(super) fn dual_ratio_test(
        &mut self,
        leaving_sign: f64,
        violation: f64,
        perturbed: bool,
        bland: bool,
    ) -> Option<RatioTestChoice> {
        let d_tol = if perturbed {
            self.dual_tol() * 0.005
        } else {
            self.dual_tol()
        };
        self.pricing.flips_buf.clear();

        let (nc, theta0, has_free) = self.collect_ratio_candidates(leaving_sign, d_tol);
        if nc == 0 {
            return None;
        }

        if has_free && let Some(choice) = self.pick_free_ratio_candidate(nc) {
            return Some(choice);
        }
        if bland {
            return Some(self.pick_bland_ratio_candidate(nc));
        }

        let p_tol = self.meta.config.primal_tol;
        let theta_lim = theta0 + 1e-15;
        let (mut best0, mut group0_count, mut group0_slope) =
            (None::<RatioCandidate>, 0usize, 0.0_f64);
        for &cand in &self.pricing.candidates[..nc] {
            if cand.ratio <= theta_lim {
                group0_count += 1;
                if best0.is_none_or(|b| is_better_harris_pivot(cand, b)) {
                    best0 = Some(cand);
                }
                group0_slope += cand.abs_alpha * (self.bc.ub[cand.var] - self.bc.lb[cand.var]);
            }
        }
        let best0 = best0?;

        if !(violation - group0_slope > p_tol && group0_slope.is_finite() && group0_count < nc) {
            return Some(RatioTestChoice {
                entering_var: best0.var,
                alpha_pq: self.pricing.row_alpha_vals[best0.var],
                has_flips: false,
            });
        }
        Some(self.run_bfrt_groups(nc, theta_lim, d_tol, violation - group0_slope, best0))
    }

    fn pick_free_ratio_candidate(&self, nc: usize) -> Option<RatioTestChoice> {
        let mut best_free: Option<(usize, f64)> = None;
        for cand in &self.pricing.candidates[..nc] {
            if self.basis.move_dir[cand.var].is_free() {
                let (j, aa) = (cand.var, cand.abs_alpha);
                if best_free.is_none_or(|(bj, ba)| aa > ba || (aa.total_cmp(&ba).is_eq() && j < bj))
                {
                    best_free = Some((j, aa));
                }
            }
        }
        best_free.map(|(q, _)| RatioTestChoice {
            entering_var: q,
            alpha_pq: self.pricing.row_alpha_vals[q],
            has_flips: false,
        })
    }

    fn pick_bland_ratio_candidate(&self, nc: usize) -> RatioTestChoice {
        let mut best = self.pricing.candidates[0];
        for &cand in &self.pricing.candidates[1..nc] {
            if cand
                .ratio
                .total_cmp(&best.ratio)
                .then_with(|| cand.var.cmp(&best.var))
                .is_lt()
            {
                best = cand;
            }
        }
        RatioTestChoice {
            entering_var: best.var,
            alpha_pq: self.pricing.row_alpha_vals[best.var],
            has_flips: false,
        }
    }

    fn run_bfrt_groups(
        &mut self,
        nc: usize,
        theta_lim: f64,
        d_tol: f64,
        mut rem_viol: f64,
        fallback_best: RatioCandidate,
    ) -> RatioTestChoice {
        let p_tol = self.meta.config.primal_tol;
        let mut flip_end = 0usize;
        for i in 0..nc {
            if self.pricing.candidates[i].ratio <= theta_lim {
                self.pricing.candidates.swap(flip_end, i);
                flip_end += 1;
            }
        }

        self.pricing.cand_heap.clear();
        for &cand in &self.pricing.candidates[flip_end..nc] {
            if cand.ratio.is_nan() {
                return RatioTestChoice {
                    entering_var: fallback_best.var,
                    alpha_pq: self.pricing.row_alpha_vals[fallback_best.var],
                    has_flips: false,
                };
            }
            self.pricing.cand_heap.push(cand);
        }
        if self.pricing.cand_heap.len() > 1 {
            for i in (0..self.pricing.cand_heap.len() / 2).rev() {
                heap_sift_down(&mut self.pricing.cand_heap, i);
            }
        }

        let mut best_cand = fallback_best;
        while let Some(c0) = heap_pop(&mut self.pricing.cand_heap) {
            let g_start = flip_end;
            let mut g_end = g_start + 1;
            self.pricing.candidates[g_start] = c0;
            let mut theta = c0.ratio + d_tol / c0.abs_alpha;
            while let Some(&top) = self.pricing.cand_heap.first() {
                if top.ratio > theta + 1e-15 {
                    break;
                }
                if let Some(c) = heap_pop(&mut self.pricing.cand_heap) {
                    self.pricing.candidates[g_end] = c;
                    g_end += 1;
                    theta = theta.min(c.ratio + d_tol / c.abs_alpha);
                }
            }

            let mut gq = self.pricing.candidates[g_start];
            let mut group_slope = gq.abs_alpha * (self.bc.ub[gq.var] - self.bc.lb[gq.var]);
            for &cand in &self.pricing.candidates[g_start + 1..g_end] {
                if is_better_harris_pivot(cand, gq) {
                    gq = cand;
                }
                group_slope += cand.abs_alpha * (self.bc.ub[cand.var] - self.bc.lb[cand.var]);
            }

            if rem_viol - group_slope > p_tol
                && group_slope.is_finite()
                && !self.pricing.cand_heap.is_empty()
            {
                rem_viol -= group_slope;
                flip_end = g_end;
            } else {
                best_cand = gq;
                break;
            }
        }

        for cand in &self.pricing.candidates[..flip_end] {
            self.pricing.flips_buf.push(cand.var);
        }
        let q = best_cand.var;
        RatioTestChoice {
            entering_var: q,
            alpha_pq: self.pricing.row_alpha_vals[q],
            has_flips: !self.pricing.flips_buf.is_empty(),
        }
    }

    fn collect_crash_candidates(
        &self,
        is_eq_row: &[bool],
        col_active: &mut [bool],
        row_deg: &mut [usize],
    ) -> Vec<CrashCandidate> {
        let n = self.model.num_cols();
        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        let has_unbounded_struct =
            (0..n).any(|j| !self.bc.lb[j].is_finite() || !self.bc.ub[j].is_finite());

        let mut cands = Vec::new();
        for j in 0..n {
            if is_fixed_bounds(self.bc.lb[j], self.bc.ub[j]) {
                continue;
            }
            let (start, end) = (col_starts[j], col_starts[j + 1]);
            let col_len = end - start;
            if col_len == 0 || col_len > MAX_CRASH_COL_LEN {
                continue;
            }
            let is_free = !self.bc.lb[j].is_finite() && !self.bc.ub[j].is_finite();
            let abs_cost = self.bc.cost[j].abs();
            if has_unbounded_struct && !is_free && abs_cost > CRASH_ZERO_TOL {
                continue;
            }
            let priority = if is_free {
                CrashPriority::Free
            } else if abs_cost <= CRASH_ZERO_TOL {
                CrashPriority::ZeroCost
            } else {
                CrashPriority::BoundedCost
            };

            let max_abs = col_vals[start..end]
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_abs <= MIN_PIVOT_COL_MAX {
                continue;
            }
            let piv_thresh = PIVOT_REL_TOL * max_abs;
            let has_eligible = col_rows[start..end]
                .iter()
                .zip(col_vals[start..end].iter())
                .any(|(&r, &v)| {
                    (is_eq_row[r] || priority == CrashPriority::Free) && v.abs() >= piv_thresh
                });
            if !has_eligible {
                continue;
            }

            col_active[j] = true;
            for pos in start..end {
                if col_vals[pos].abs() > CRASH_ZERO_TOL {
                    row_deg[col_rows[pos]] += 1;
                }
            }
            cands.push(CrashCandidate {
                priority,
                col_len,
                abs_cost,
                col: j,
            });
        }

        cands.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| a.col_len.cmp(&b.col_len))
                .then_with(|| a.abs_cost.total_cmp(&b.abs_cost))
                .then_with(|| a.col.cmp(&b.col))
        });
        cands
    }

    pub(super) fn apply_triangular_crash_basis(&mut self) -> usize {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        let mut is_eq_row = vec![false; m];
        let mut eq_count = 0usize;
        for (r, slot) in is_eq_row.iter_mut().enumerate() {
            if is_fixed_bounds(self.bc.lb[n + r], self.bc.ub[n + r]) {
                *slot = true;
                eq_count += 1;
            }
        }
        if eq_count == 0 {
            return 0;
        }

        let mut col_active = vec![false; n];
        let mut row_deg = vec![0usize; m];
        let cands = self.collect_crash_candidates(&is_eq_row, &mut col_active, &mut row_deg);
        if cands.is_empty() {
            return 0;
        }

        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        let mut row_marked = vec![false; m];
        let mut placed = 0usize;
        for CrashCandidate {
            priority, col: j, ..
        } in cands
        {
            if !col_active[j] {
                continue;
            }
            col_active[j] = false;

            let (start, end) = (col_starts[j], col_starts[j + 1]);
            let (mut max_abs, mut touches_marked) = (0.0_f64, false);
            for pos in start..end {
                let a = col_vals[pos].abs();
                if a <= CRASH_ZERO_TOL {
                    continue;
                }
                let r = col_rows[pos];
                row_deg[r] = row_deg[r].saturating_sub(1);
                touches_marked |= row_marked[r];
                max_abs = max_abs.max(a);
            }
            if touches_marked || max_abs <= MIN_PIVOT_COL_MAX {
                continue;
            }
            let Some(r) = select_ltssf_pivot_row(
                &col_rows[start..end],
                &col_vals[start..end],
                &is_eq_row,
                &row_deg,
                priority,
                PIVOT_REL_TOL * max_abs,
            ) else {
                continue;
            };

            row_marked[r] = true;
            let logical = n + r;
            self.basis.basic_vars[r] = j;
            self.basis.var_status[j] = VarStatus::basic(r);
            self.basis.move_dir[j] = MoveDir::Blocked;
            let log_st = default_nonbasic_status(self.bc.lb[logical], self.bc.ub[logical], 0.0);
            self.basis.var_status[logical] = log_st;
            self.basis.move_dir[logical] = MoveDir::from_status(log_st);
            placed += 1;

            deactivate_blocked_cols(&self.model, r, &mut col_active, &mut row_deg);
        }
        placed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::dual_simplex::RefactorCause;
    use crate::lp::{LpConfig, LpProblem, LpStatus};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn brute_select(
        x_basic: &[f64],
        basic_lb: &[f64],
        basic_ub: &[f64],
        dse_weights: &[f64],
        p_tol: f64,
    ) -> Option<(usize, f64, f64)> {
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for p in 0..x_basic.len() {
            let Some((viol, sign)) = row_violation(x_basic[p], basic_lb[p], basic_ub[p], p_tol)
            else {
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
        let (m, p_tol) = (400, 1e-7);
        let (mut x_basic, basic_lb, basic_ub, mut dse_weights) =
            (vec![0.0; m], vec![0.0; m], vec![10.0; m], vec![1.0; m]);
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
        let (x_basic, basic_lb, basic_ub, dse_weights) = (
            vec![-1e-6; m],
            vec![0.0; m],
            vec![1.0; m],
            vec![f64::INFINITY; m],
        );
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
            solver.bc.lb[j] = 0.0;
            solver.bc.ub[j] = 10.0;
        }
        solver.pricing.row_alpha_idx = vec![0, 1, 2, 3];
        solver.pricing.row_alpha_vals[0] = -0.1;
        solver.pricing.row_alpha_vals[1] = -2.0;
        solver.pricing.row_alpha_vals[2] = -0.5;
        solver.pricing.row_alpha_vals[3] = 1.0;
        solver.basis.reduced_costs[0] = 0.1;
        solver.basis.reduced_costs[1] = 2.0 + 1e-8;
        solver.basis.reduced_costs[2] = 5.0;

        let res = solver.dual_ratio_test(-1.0, 0.5, false, false);
        assert!(res.is_some());
        if let Some(choice) = res {
            assert_eq!(choice.entering_var, 1);
            assert!((choice.alpha_pq - (-2.0)).abs() < 1e-15);
            assert!(!choice.has_flips);
        }
        assert_eq!(solver.pricing.flips_buf, [] as [usize; 0]);
    }

    #[test]
    fn bfrt_flips_multiple_harris_groups_and_stops_at_blocking_group() {
        let mut solver = make_solver_with_cols(4);
        for j in 0..4 {
            solver.set_var_status(j, VarStatus::AT_LOWER);
            solver.bc.lb[j] = 0.0;
            solver.bc.ub[j] = 1.0;
        }
        solver.bc.ub[3] = f64::INFINITY;
        solver.pricing.row_alpha_idx = vec![0, 1, 2, 3];
        solver.pricing.row_alpha_vals[0] = -1.0;
        solver.pricing.row_alpha_vals[1] = -1.0;
        solver.pricing.row_alpha_vals[2] = -2.0;
        solver.pricing.row_alpha_vals[3] = -1.0;
        solver.basis.reduced_costs[0] = 1.0;
        solver.basis.reduced_costs[1] = 2.0;
        solver.basis.reduced_costs[2] = 6.0;
        solver.basis.reduced_costs[3] = 4.0;

        let res = solver.dual_ratio_test(-1.0, 3.5, false, false);
        assert!(res.is_some());
        if let Some(choice) = res {
            assert_eq!(choice.entering_var, 2);
            assert!((choice.alpha_pq - (-2.0)).abs() < 1e-15);
            assert!(choice.has_flips);
        }
        let mut flips = solver.pricing.flips_buf.clone();
        flips.sort_unstable();
        assert_eq!(flips, vec![0, 1]);
    }

    #[test]
    fn bfrt_never_flips_last_group_even_when_total_slope_below_violation() {
        let mut solver = make_solver_with_cols(2);
        for j in 0..2 {
            solver.set_var_status(j, VarStatus::AT_LOWER);
            solver.bc.lb[j] = 0.0;
            solver.bc.ub[j] = 1.0;
        }
        solver.pricing.row_alpha_idx = vec![0, 1];
        solver.pricing.row_alpha_vals[0] = -1.0;
        solver.pricing.row_alpha_vals[1] = -1.0;
        solver.basis.reduced_costs[0] = 1.0;
        solver.basis.reduced_costs[1] = 3.0;

        let res = solver.dual_ratio_test(-1.0, 100.0, false, false);
        assert!(res.is_some());
        if let Some(choice) = res {
            assert_eq!(choice.entering_var, 1);
            assert!(choice.has_flips);
        }
        assert_eq!(solver.pricing.flips_buf, vec![0]);
    }

    #[test]
    fn free_var_and_bland_rule_never_flip() {
        let mut solver = make_solver_with_cols(3);
        solver.set_var_status(0, VarStatus::AT_LOWER);
        solver.set_var_status(1, VarStatus::AT_LOWER);
        solver.set_var_status(2, VarStatus::ZERO);
        solver.pricing.row_alpha_idx = vec![0, 1, 2];
        solver.pricing.row_alpha_vals[0] = -1.0;
        solver.pricing.row_alpha_vals[1] = -2.0;
        solver.pricing.row_alpha_vals[2] = 0.5;
        solver.basis.reduced_costs[0] = 1.0;
        solver.basis.reduced_costs[1] = 2.0;
        solver.basis.reduced_costs[2] = 0.0;

        let res = solver.dual_ratio_test(-1.0, 50.0, false, false);
        assert!(res.is_some());
        if let Some(choice) = res {
            assert_eq!(choice.entering_var, 2);
            assert!(!choice.has_flips);
        }

        solver.set_var_status(2, VarStatus::FIXED);
        let res_bland = solver.dual_ratio_test(-1.0, 50.0, false, true);
        assert!(res_bland.is_some());
        if let Some(choice_bland) = res_bland {
            assert_eq!(choice_bland.entering_var, 0);
            assert!(!choice_bland.has_flips);
        }
    }

    fn build_coupled_dense_plus_sparse_eq_lp(k: usize, unbounded: bool) -> LpProblem {
        let num_cols = k + 1;
        let vars = (0..num_cols)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: if unbounded { f64::INFINITY } else { 10.0 },
                obj: if unbounded { 0.0 } else { 1.0 + j as f64 },
            })
            .collect();
        let mut rows = vec![ConstraintRow {
            name: "dense_eq".to_string(),
            sense: RowSense::Eq,
            lhs: (2 * num_cols) as f64,
            rhs: (2 * num_cols) as f64,
            cols: (0..num_cols).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![2.0; num_cols],
        }];
        for i in 0..k {
            rows.push(ConstraintRow {
                name: format!("sparse_eq_{i}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(i as u32)],
                vals: vec![1.0],
            });
        }
        rows.push(ConstraintRow {
            name: "equal_col_len_ineq".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 10.0,
            cols: vec![ColIdx(k as u32)],
            vals: vec![1.0],
        });
        let prob = MipProblem::new(
            "ltssf_coupled_eq".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        for j in 0..num_cols {
            assert_eq!(lp.col_starts[j + 1] - lp.col_starts[j], 2);
        }
        lp
    }

    #[test]
    fn active_deg_row_select_avoids_dense_row_and_preserves_triangularity_and_dual_feasibility() {
        for unbounded in [false, true] {
            let k = 12usize;
            let lp = build_coupled_dense_plus_sparse_eq_lp(k, unbounded);
            let cfg = LpConfig {
                use_scaling: false,
                ..LpConfig::default()
            };
            let mut solver = DualSimplexSolver::new(&lp, false);
            solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);

            let placed = solver.apply_triangular_crash_basis();
            assert_eq!(placed, k + 1);
            let n = lp.num_cols;
            for i in 0..k {
                assert_eq!(solver.basis.basic_vars[i + 1], i);
                assert_eq!(solver.basis.var_status[i], VarStatus::basic(i + 1));
                assert!(!solver.basis.var_status[n + i + 1].is_basic());
            }
            assert_eq!(solver.basis.basic_vars[0], k);
            assert_eq!(solver.basis.var_status[k], VarStatus::basic(0));
            assert!(!solver.basis.var_status[n].is_basic());

            solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
            assert_eq!(solver.meta.solve_telemetry.singular_rebuilds, 0);
            solver.align_nonbasic_statuses();
            assert!(solver.max_dual_infeas() <= solver.dual_tol());

            let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
            assert_eq!(sol.status, LpStatus::Optimal);
            for (j, &xj) in sol.primal.iter().enumerate() {
                assert!((xj - 1.0).abs() <= 1e-9, "x[{j}] = {xj}, expected 1.0");
            }
        }
    }

    #[test]
    fn sparse_col_ordering_places_sparse_column_before_denser_low_deg_column() {
        let vars = vec![
            Variable {
                name: "x_dense".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
            Variable {
                name: "x_sparse".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
        ];
        let mut rows = vec![
            ConstraintRow {
                name: "eq_deg1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            },
            ConstraintRow {
                name: "eq_shared".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        for i in 0..4 {
            rows.push(ConstraintRow {
                name: format!("ineq_{i}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 10.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            });
        }
        let prob = MipProblem::new(
            "sparse_first_order".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);

        assert_eq!(solver.apply_triangular_crash_basis(), 1);
        assert_eq!(solver.basis.basic_vars[1], 1);
        assert!(!solver.basis.var_status[0].is_basic());

        solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
        assert_eq!(solver.meta.solve_telemetry.singular_rebuilds, 0);
        solver.align_nonbasic_statuses();
        assert!(solver.max_dual_infeas() <= solver.dual_tol());
    }

    #[test]
    fn crash_accepts_columns_up_to_len_32_and_preserves_unbounded_cost_guard() {
        let m = 32usize;
        let vars = vec![
            Variable {
                name: "x_zero_cost_len24".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 0.0,
            },
            Variable {
                name: "x_nonzero_cost_unbd".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 5.0,
            },
        ];
        let rows = (0..m)
            .map(|r| ConstraintRow {
                name: format!("eq_{r}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(u32::from(r >= 24))],
                vals: vec![1.0],
            })
            .collect();
        let prob = MipProblem::new(
            "ltssf_len32_guard".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);

        assert_eq!(solver.apply_triangular_crash_basis(), 1);
        assert!(solver.basis.var_status[0].is_basic());
        assert!(!solver.basis.var_status[1].is_basic());

        solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
        assert_eq!(solver.meta.solve_telemetry.singular_rebuilds, 0);
        solver.align_nonbasic_statuses();
        assert!(solver.max_dual_infeas() <= solver.dual_tol());
    }
}
