//! Dual-locking variable fixing, single-lock inequality tightening, VUB binary dual aggregation,
//! and Shewchuk exact IEEE-754 floating-point expansion arithmetic.

use crate::arith::add_directed;
use crate::budget::Budget;
use crate::presolve::state::PresolveState;
use crate::presolve::substitutions::is_exact_int_row_pivot;
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;

const MAX_DUAL_AGG_ROW_LEN: usize = 4_096;

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virt = s - a;
    (s, (a - (s - b_virt)) + (b - b_virt))
}

#[inline]
fn two_prod(a: f64, b: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some((0.0, 0.0));
    }
    let p = a * b;
    if !p.is_finite() || p.abs() < 1e-290 {
        return None;
    }
    let err = a.mul_add(b, -p);
    err.is_finite().then_some((p, err))
}

/// Non-overlapping IEEE-754 floating-point expansion (Shewchuk `Grow-Expansion` + `Compress`)
/// for zero-tolerance certification of near-equality presolve conditions.
pub(super) struct ExactExpansion {
    terms: Vec<f64>,
    overflowed: bool,
}

impl ExactExpansion {
    pub(super) fn new() -> Self {
        Self {
            terms: Vec::with_capacity(8),
            overflowed: false,
        }
    }

    pub(super) fn add(&mut self, b: f64) {
        if self.overflowed || b == 0.0 {
            return;
        }
        if !b.is_finite() {
            self.overflowed = true;
            return;
        }
        let mut q = b;
        let mut write = 0usize;
        for i in 0..self.terms.len() {
            let (q_new, h) = two_sum(q, self.terms[i]);
            if !q_new.is_finite() || !h.is_finite() {
                self.overflowed = true;
                return;
            }
            q = q_new;
            if h != 0.0 {
                self.terms[write] = h;
                write += 1;
            }
        }
        self.terms.truncate(write);
        if q != 0.0 {
            self.terms.push(q);
        }
        if self.terms.len() > 16 {
            self.compress();
        }
    }

    pub(super) fn add_prod(&mut self, a: f64, b: f64) {
        if self.overflowed {
            return;
        }
        match two_prod(a, b) {
            Some((p, err)) => {
                self.add(p);
                self.add(err);
            }
            None => self.overflowed = true,
        }
    }

    pub(super) fn compress(&mut self) {
        if self.overflowed || self.terms.len() <= 1 {
            return;
        }
        let n = self.terms.len();
        let mut bottom = n - 1;
        let mut q = self.terms[bottom];
        for i in (0..n - 1).rev() {
            let (q_new, h) = two_sum(q, self.terms[i]);
            if !q_new.is_finite() || !h.is_finite() {
                self.overflowed = true;
                return;
            }
            if h == 0.0 {
                q = q_new;
            } else {
                self.terms[bottom] = q_new;
                bottom -= 1;
                q = h;
            }
        }
        self.terms[bottom] = q;

        let mut top = 0usize;
        for i in (bottom + 1)..n {
            let (q_new, h) = two_sum(self.terms[i], q);
            if !q_new.is_finite() || !h.is_finite() {
                self.overflowed = true;
                return;
            }
            if h != 0.0 {
                self.terms[top] = h;
                top += 1;
            }
            q = q_new;
        }
        self.terms[top] = q;
        self.terms.truncate(top + 1);
        if self.terms.len() == 1 && self.terms[0] == 0.0 {
            self.terms.clear();
        }
    }

    pub(super) fn exact_sign(&mut self) -> Option<i8> {
        self.compress();
        if self.overflowed {
            return None;
        }
        self.terms
            .iter()
            .rev()
            .find_map(|&t| (t != 0.0).then_some(if t > 0.0 { 1 } else { -1 }))
            .or(Some(0))
    }

    pub(super) fn approx_f64(&mut self) -> Option<f64> {
        self.compress();
        (!self.overflowed).then(|| self.terms.last().copied().unwrap_or(0.0))
    }
}

pub(super) struct VarLocks {
    pub(super) down: Vec<u32>,
    pub(super) up: Vec<u32>,
    pub(super) down_row: Vec<u32>,
    pub(super) up_row: Vec<u32>,
}

pub(super) fn compute_var_locks(st: &PresolveState<'_>, budget: Budget) -> Option<VarLocks> {
    let n = st.num_vars();
    let (mut down, mut up, mut down_row, mut up_row) =
        (vec![0u32; n], vec![0u32; n], vec![0u32; n], vec![0u32; n]);
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let (has_lhs, has_rhs, r_u32) = (
            st.row_lhs[i].is_finite(),
            st.row_rhs[i].is_finite(),
            i as u32,
        );
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a == 0.0 {
                continue;
            }
            let (inc_up, inc_dn) = if a > 0.0 {
                (has_rhs, has_lhs)
            } else {
                (has_lhs, has_rhs)
            };
            if inc_up {
                up[j] += 1;
                up_row[j] = r_u32;
            }
            if inc_dn {
                down[j] += 1;
                down_row[j] = r_u32;
            }
        }
    }
    Some(VarLocks {
        down,
        up,
        down_row,
        up_row,
    })
}

/// Pass C: Dual-locking variable fixing for zero-lock variables with favorable or zero cost.
pub(super) fn apply_dual_locking(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let obj_sign = st.obj_sign();
    let mut changed = false;
    for j in 0..st.num_vars() {
        if st.substituted[j] || (st.ub[j] - st.lb[j]).abs() <= BOUND_TOL {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        if locks.down[j] == 0 && st.lb[j].is_finite() && c_min >= 0.0 {
            st.witness_fix_var(j, st.lb[j], "presolve_dual_lock_lb");
            st.ub[j] = st.lb[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        } else if locks.up[j] == 0 && st.ub[j].is_finite() && c_min <= 0.0 {
            st.witness_fix_var(j, st.ub[j], "presolve_dual_lock_ub");
            st.lb[j] = st.ub[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    if changed {
        st.verify_debug_witness("presolve_dual_locking");
    }
    changed
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LockPushDir {
    Down,
    Up,
}

#[derive(Clone, Copy)]
struct SingleLockCand {
    row: usize,
    push_dir: LockPushDir,
    is_deg2: bool,
}

/// Pass C2 (dual-valid): Tightens single-lock inequality rows to equalities when pushing the
/// pivot to equality preserves optimality, box bounds, and integrality.
pub(super) fn tighten_single_lock_rows_to_eq(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let (n, m, obj_sign) = (st.num_vars(), st.active_rows.len(), st.obj_sign());
    let (mut col_is_pivot, mut col_in_tightened, mut row_tightened) =
        (vec![false; n], vec![false; n], vec![false; m]);
    let mut changed = false;

    for j in 0..n {
        if col_in_tightened[j] || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let up_cand =
            (locks.up[j] == 1 && locks.down[j] >= 1 && c_min <= 0.0).then_some(SingleLockCand {
                row: locks.up_row[j] as usize,
                push_dir: LockPushDir::Up,
                is_deg2: locks.down[j] == 1,
            });
        let down_cand =
            (locks.down[j] == 1 && locks.up[j] >= 1 && c_min >= 0.0).then_some(SingleLockCand {
                row: locks.down_row[j] as usize,
                push_dir: LockPushDir::Down,
                is_deg2: locks.up[j] == 1,
            });
        let cands = match (up_cand, down_cand) {
            (Some(u), Some(d)) if st.row_cols[d.row].len() < st.row_cols[u.row].len() => {
                [Some(d), Some(u)]
            }
            (u, d) => [u, d],
        };
        let Some(cand) = cands.into_iter().flatten().find(|&cand| {
            !row_tightened[cand.row] && can_tighten_single_lock_row(st, cand, j, &col_is_pivot)
        }) else {
            continue;
        };
        let r = cand.row;
        let bound = if st.row_rhs[r].is_finite() {
            st.row_lhs[r] = st.row_rhs[r];
            st.row_rhs[r]
        } else {
            st.row_rhs[r] = st.row_lhs[r];
            st.row_lhs[r]
        };
        st.witness_solve_row_for_col(r, j, bound, "presolve_single_lock_eq");
        st.check_row_paranoia(
            r,
            "presolve_single_lock_eq_le",
            "presolve_single_lock_eq_ge",
        );
        row_tightened[r] = true;
        col_is_pivot[j] = true;
        for &c in &st.row_cols[r] {
            col_in_tightened[c] = true;
        }
        changed = true;
    }
    if changed {
        st.verify_debug_witness("presolve_single_lock_eq");
    }
    changed
}

fn can_tighten_single_lock_row(
    st: &PresolveState<'_>,
    cand: SingleLockCand,
    j: usize,
    col_is_pivot: &[bool],
) -> bool {
    let r = cand.row;
    let (has_lhs, has_rhs) = (st.row_lhs[r].is_finite(), st.row_rhs[r].is_finite());
    if !st.active_rows[r] || !(2..=256).contains(&st.row_cols[r].len()) || has_lhs == has_rhs {
        return false;
    }
    let (mut piv_pos, mut piv_a, mut unfixed) = (None, 0.0_f64, 0usize);
    for (p, (&c, &a)) in st.row_cols[r].iter().zip(st.row_vals[r].iter()).enumerate() {
        if col_is_pivot[c] {
            return false;
        }
        if a == 0.0 || st.substituted[c] || st.is_fixed(c) {
            continue;
        }
        unfixed += 1;
        if c == j {
            if piv_pos.is_some() {
                return false;
            }
            piv_pos = Some(p);
            piv_a = a;
        }
    }
    let Some(pos) = piv_pos else { return false };
    let lock_dir = if (has_rhs && piv_a > 0.0) || (has_lhs && piv_a < 0.0) {
        LockPushDir::Up
    } else {
        LockPushDir::Down
    };
    if unfixed < 2
        || (!cand.is_deg2 && unfixed > 2)
        || piv_a.abs() < 1e-9
        || lock_dir != cand.push_dir
    {
        return false;
    }
    let bound = if has_rhs {
        st.row_rhs[r]
    } else {
        st.row_lhs[r]
    };
    let fav_bound = match cand.push_dir {
        LockPushDir::Up => st.ub[j],
        LockPushDir::Down => st.lb[j],
    };
    if fav_bound.is_finite()
        && !single_lock_row_implies_favorable_bound_exact(st, r, j, has_rhs, bound, fav_bound)
    {
        return false;
    }
    st.var_types[j] == VarType::Continuous || is_exact_int_row_pivot(st, r, pos, piv_a, bound)
}

fn single_lock_row_implies_favorable_bound_exact(
    st: &PresolveState<'_>,
    r: usize,
    j: usize,
    has_rhs: bool,
    bound: f64,
    fav_bound: f64,
) -> bool {
    let sign = if has_rhs { 1.0 } else { -1.0 };
    let mut exp = ExactExpansion::new();
    exp.add(sign * bound);
    for (&c, &a) in st.row_cols[r].iter().zip(st.row_vals[r].iter()) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] {
            return false;
        }
        let d = sign * a;
        let x_val = if c == j {
            fav_bound
        } else if d > 0.0 {
            st.lb[c]
        } else {
            st.ub[c]
        };
        if !x_val.is_finite() {
            return false;
        }
        exp.add_prod(-d, x_val);
    }
    matches!(exp.exact_sign(), Some(-1 | 0))
}

#[derive(Debug, Clone, Copy)]
struct RowAggSummary {
    rhs_norm: f64,
    sign: f64,
    max_act_up: f64,
    min_act_lo: f64,
    top1: Option<(usize, f64)>,
    top2: Option<(usize, f64)>,
}

#[inline]
fn is_true_binary(st: &PresolveState<'_>, col: usize) -> bool {
    !st.substituted[col]
        && st.var_types[col] == VarType::Binary
        && st.lb[col] == 0.0
        && st.ub[col].to_bits() == 1.0_f64.to_bits()
}

fn directed_term_bounds(coeff: f64, lb: f64, ub: f64) -> Option<(f64, f64)> {
    if !coeff.is_finite() || !lb.is_finite() || !ub.is_finite() {
        return None;
    }
    let (p_lo, p_hi) = (coeff * lb, coeff * ub);
    if !p_lo.is_finite() || !p_hi.is_finite() {
        return None;
    }
    let (mn, mx) = if p_lo <= p_hi {
        (p_lo, p_hi)
    } else {
        (p_hi, p_lo)
    };
    let lo = if mn == 0.0 { 0.0 } else { mn.next_down() };
    let hi = if mx == 0.0 { 0.0 } else { mx.next_up() };
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn summarize_one_sided_row(st: &PresolveState<'_>, row: usize) -> Option<RowAggSummary> {
    let (has_lhs, has_rhs) = (st.row_lhs[row].is_finite(), st.row_rhs[row].is_finite());
    if !st.active_rows[row]
        || !(2..=MAX_DUAL_AGG_ROW_LEN).contains(&st.row_cols[row].len())
        || has_lhs == has_rhs
    {
        return None;
    }
    let (sign, rhs_norm) = if has_rhs {
        (1.0_f64, st.row_rhs[row])
    } else {
        (-1.0_f64, -st.row_lhs[row])
    };
    if !rhs_norm.is_finite() {
        return None;
    }
    let (mut max_act_up, mut min_act_lo) = (0.0_f64, 0.0_f64);
    let mut top1: Option<(usize, f64)> = None;
    let mut top2: Option<(usize, f64)> = None;
    for (&col, &raw_a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if raw_a == 0.0 {
            continue;
        }
        if st.substituted[col] {
            return None;
        }
        let coeff = sign * raw_a;
        let (t_lo, t_hi) = directed_term_bounds(coeff, st.lb[col], st.ub[col])?;
        min_act_lo = add_directed(min_act_lo, t_lo, false);
        max_act_up = add_directed(max_act_up, t_hi, true);
        if !min_act_lo.is_finite() || !max_act_up.is_finite() {
            return None;
        }
        if coeff.abs() > 1e-12 && is_true_binary(st, col) {
            if top1.is_none_or(|(_, v)| coeff.abs() > v.abs()) {
                top2 = top1;
                top1 = Some((col, coeff));
            } else if top2.is_none_or(|(_, v)| coeff.abs() > v.abs()) {
                top2 = Some((col, coeff));
            }
        }
    }
    top1?;
    Some(RowAggSummary {
        rhs_norm,
        sign,
        max_act_up,
        min_act_lo,
        top1,
        top2,
    })
}

fn find_col_coeff_unique(st: &PresolveState<'_>, row: usize, col: usize, sign: f64) -> Option<f64> {
    let mut found = None;
    for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if c == col && a != 0.0 {
            if found.is_some() {
                return None;
            }
            found = Some(sign * a);
        }
    }
    found
}

fn row_max_act_if_y_relaxes_le_rhs_exact(
    st: &PresolveState<'_>,
    row: usize,
    summary: RowAggSummary,
    y_col: usize,
    d_y: f64,
) -> bool {
    let mut exp = ExactExpansion::new();
    exp.add(-summary.rhs_norm);
    for (&col, &raw_a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if raw_a == 0.0 {
            continue;
        }
        if st.substituted[col] {
            return false;
        }
        let coeff = summary.sign * raw_a;
        if col == y_col {
            if d_y < 0.0 {
                exp.add(coeff);
            }
            continue;
        }
        let bnd = if coeff > 0.0 { st.ub[col] } else { st.lb[col] };
        if !bnd.is_finite() {
            return false;
        }
        exp.add_prod(coeff, bnd);
    }
    matches!(exp.exact_sign(), Some(-1 | 0))
}

fn check_vub_candidate(
    st: &PresolveState<'_>,
    row: usize,
    summary: RowAggSummary,
    col_j: usize,
    push_up: bool,
) -> Option<(usize, f64, f64)> {
    let d_j = find_col_coeff_unique(st, row, col_j, summary.sign)?;
    if (push_up && d_j <= 0.0) || (!push_up && d_j >= 0.0) {
        return None;
    }
    let (y_col, d_y) = [summary.top1, summary.top2]
        .into_iter()
        .flatten()
        .find(|&(c, _)| c != col_j)?;
    if !is_true_binary(st, y_col)
        || find_col_coeff_unique(st, row, y_col, summary.sign)?.to_bits() != d_y.to_bits()
    {
        return None;
    }

    let (abs_dj, abs_dy) = (d_j.abs(), d_y.abs());
    let scale = 1.0_f64.max(summary.rhs_norm.abs()).max(abs_dy);
    let max_if_relax = add_directed(summary.max_act_up, -abs_dy, true);
    if max_if_relax > summary.rhs_norm
        && (max_if_relax > summary.rhs_norm + 1e-10 * scale
            || !row_max_act_if_y_relaxes_le_rhs_exact(st, row, summary, y_col, d_y))
    {
        return None;
    }
    let min_if_conflict = add_directed(
        add_directed(summary.min_act_lo, abs_dy, false),
        abs_dj,
        false,
    );
    if min_if_conflict <= summary.rhs_norm + FEAS_TOL * scale
        || (d_j * d_y > 0.0 && st.row_cols[row].len() <= 2)
    {
        return None;
    }
    let (offset, slope) = if d_j * d_y < 0.0 {
        (0.0, 1.0)
    } else {
        (1.0, -1.0)
    };
    Some((y_col, offset, slope))
}

/// Applies sound VUB binary dual aggregation (`x_j = y` or `x_j = 1 - y`) for single-lock
/// binaries with exact favorable/zero cost.
pub(super) fn apply_vub_dual_aggregation(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 0.0, budget) else {
        return false;
    };
    let (n, m, obj_sign) = (st.num_vars(), st.active_rows.len(), st.obj_sign());
    let mut is_target = vec![false; n];
    let mut row_cache: Vec<Option<Option<RowAggSummary>>> = vec![None; m];
    let mut changed = false;

    for col_j in 0..n {
        if col_j.is_multiple_of(4_096) && budget.is_time_exceeded() {
            break;
        }
        if is_target[col_j] || !is_true_binary(st, col_j) {
            continue;
        }
        let c_min = obj_sign * st.work_obj[col_j];
        let cands = [
            (locks.up[col_j] == 1 && c_min <= 0.0).then_some((locks.up_row[col_j] as usize, true)),
            (locks.down[col_j] == 1 && c_min >= 0.0)
                .then_some((locks.down_row[col_j] as usize, false)),
        ];
        let matched = cands.into_iter().flatten().find_map(|(row, push_up)| {
            let summary =
                (*row_cache[row].get_or_insert_with(|| summarize_one_sided_row(st, row)))?;
            check_vub_candidate(st, row, summary, col_j, push_up)
        });
        let Some((y_col, offset, slope)) = matched else {
            continue;
        };

        if let Some(y_val) = st
            .debug_sol
            .as_ref()
            .and_then(|d| d.values.get(y_col).copied())
        {
            st.witness_fix_var(col_j, offset + slope * y_val, "presolve_vub_dual_agg");
        }
        is_target[y_col] = true;
        for &r in &col_rows[col_j] {
            if r < row_cache.len() {
                row_cache[r] = None;
            }
        }
        st.commit_linear_sub(
            usize::MAX,
            col_j,
            offset,
            vec![(y_col, slope)],
            &mut col_rows,
            Some(("presolve_vub_dual_agg_le", "presolve_vub_dual_agg_ge")),
        );
        changed = true;
    }

    if changed {
        st.verify_debug_witness("presolve_vub_dual_agg");
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::ExactExpansion;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().map(|&c| ColIdx(c)).collect(),
            vals: vals.to_vec(),
        }
    }

    #[test]
    fn exact_expansion_rejects_massive_cancellation_hidden_residual() {
        let mut exp = ExactExpansion::new();
        exp.add(1e9);
        exp.add(-1e9);
        exp.add(0.0005);
        assert_eq!(exp.exact_sign(), Some(1));

        let mut extreme = ExactExpansion::new();
        extreme.add(1e15);
        extreme.add(1e-15);
        extreme.add(-1e15);
        assert_eq!(extreme.exact_sign(), Some(1));
        assert!((extreme.approx_f64().unwrap_or(f64::NAN) - 1e-15).abs() <= 1e-30);
    }

    #[test]
    fn exact_expansion_certifies_exact_zero_vub_cancellation() {
        let mut exp = ExactExpansion::new();
        for _ in 0..1000 {
            exp.add_prod(1.0, 1.0);
        }
        exp.add_prod(-1000.0, 1.0);
        assert_eq!(exp.exact_sign(), Some(0));
    }

    #[test]
    fn exact_expansion_preserves_fma_product_error_terms() {
        let a = 1.0 + 2.0_f64.powi(-30);
        let b = 1.0 - 2.0_f64.powi(-30);
        let mut exp = ExactExpansion::new();
        exp.add_prod(a, b);
        exp.add(-1.0);
        assert_eq!(exp.exact_sign(), Some(-1));
    }

    #[test]
    fn single_lock_row_tightening_eliminates_binary_and_avoids_cycle() {
        let prob = MipProblem::new(
            "single_lock_bin".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", 0.0),
                bin("x1", 3.0),
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -1.0,
                },
            ],
            vec![
                le_row("up", &[0, 1], &[1.0, 1.0], 1.0),
                le_row("down", &[0, 2], &[-10.0, 1.0], 0.0),
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert!(pre.stats.vars_substituted >= 1);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-10.0)).abs() < 1e-6);

        let cycle = MipProblem::new(
            "single_lock_cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
            ],
            vec![
                le_row("c0", &[0, 1], &[1.0, -1.0], 1.0),
                le_row("c1", &[0, 1], &[-1.0, 1.0], 1.0),
            ],
        );
        assert_ne!(
            presolve_mip(&cycle, None).status,
            PresolveStatus::Infeasible
        );
        assert_eq!(
            solve_mip(&cycle, &SolveConfig::default())
                .stats
                .primal_bound,
            Some(0.0)
        );
    }

    #[test]
    fn single_lock_batch_shares_non_pivot_vars_soundly() {
        let batch = MipProblem::new(
            "single_lock_batch".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", -3.0),
                bin("x1", -2.0),
                bin("x2", -1.0),
                Variable {
                    name: "y0".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 100.0,
                    obj: 0.0,
                },
                Variable {
                    name: "y1".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 100.0,
                    obj: 0.0,
                },
            ],
            vec![
                le_row("r0", &[0, 1, 3], &[1.0, 1.0, -1.0], 0.0),
                le_row("r1", &[0, 2, 4], &[1.0, 1.0, -1.0], 0.0),
                le_row("cap", &[3, 4], &[1.0, 1.0], 1.0),
            ],
        );
        assert!(presolve_mip(&batch, None).stats.vars_substituted >= 2);
        let out_b = solve_mip(&batch, &SolveConfig::default());
        assert!((out_b.stats.primal_bound.unwrap_or(f64::NAN) - (-2.0)).abs() < 1e-6);
    }

    #[test]
    fn vub_dual_agg_eliminates_multi_var_vub_and_preserves_paranoia_witness() {
        let prob = MipProblem::new(
            "vub_pos".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", -3.0),
                bin("x1", -2.0),
                bin("y", 4.0),
                bin("z", 1.0),
            ],
            vec![
                le_row("r_vub", &[0, 1, 2], &[1.0, 1.0, -2.0], 0.0),
                le_row("r_dn", &[0, 1, 3], &[-1.0, -1.0, 1.0], 0.0),
                ConstraintRow {
                    name: "r_ge".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 1.0, 1.0, 0.0], 1e-6);
        assert!(presolve_mip(&prob, Some(&dbg)).stats.vars_substituted >= 2);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-1.0)).abs() <= 1e-6);
    }

    #[test]
    fn vub_dual_agg_rejects_tiny_unfavorable_cost_and_sum_conflict() {
        let prob_cost = MipProblem::new(
            "vub_neg_cost".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1e-13), bin("y", 0.0), bin("z", 0.0)],
            vec![
                le_row("r_vub", &[0, 1], &[1.0, -1.0], 0.0),
                le_row("r_dn", &[0, 2], &[-1.0, 1.0], 0.0),
                le_row("r_y", &[1, 2], &[-1.0, -1.0], -1.0),
            ],
        );
        let pre = presolve_mip(&prob_cost, None);
        assert_eq!(
            pre.stats
                .passes
                .get("vub_dual_agg")
                .map_or(0, |e| e.vars_substituted),
            0
        );

        let prob_sum = MipProblem::new(
            "vub_neg_sum".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -3.0), bin("x1", -2.0), bin("y", 1.0)],
            vec![le_row("r_pack", &[0, 1, 2], &[1.0, 1.0, -1.0], 0.0)],
        );
        let out = solve_mip(&prob_sum, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-2.0)).abs() <= 1e-6);
    }

    fn exact_i128_opt(
        n: usize,
        objs: &[i128],
        rows_i: &[(Vec<(usize, i128)>, i128)],
    ) -> Option<(i128, usize)> {
        let mut best: Option<(i128, usize)> = None;
        for mask in 0..(1usize << n) {
            let feas = rows_i.iter().all(|(terms, rhs)| {
                terms
                    .iter()
                    .map(|&(j, c)| if (mask >> j) & 1 != 0 { c } else { 0 })
                    .sum::<i128>()
                    <= *rhs
            });
            if feas {
                let obj: i128 = (0..n)
                    .map(|j| if (mask >> j) & 1 != 0 { objs[j] } else { 0 })
                    .sum();
                if best.is_none_or(|(b, _)| obj < b) {
                    best = Some((obj, mask));
                }
            }
        }
        best
    }

    fn build_scaled_case(
        case: usize,
        scale_i: i128,
        next_u64: &mut impl FnMut() -> u64,
    ) -> (MipProblem, Option<(i128, usize)>) {
        let big_i: i128 = 1_000_000_000 * scale_i;
        let tiny_choices: [i128; 5] = [5, 10, 50, 100, -5];
        let obj_choices: [i128; 6] = [-50_000, -10_000, -5_000, 5_000, 10_000, 20_000];
        let (n, m) = (4 + (next_u64() as usize % 3), 3 + (next_u64() as usize % 3));
        let objs: Vec<i128> = (0..n)
            .map(|_| obj_choices[next_u64() as usize % obj_choices.len()])
            .collect();
        let t2 = tiny_choices[next_u64() as usize % tiny_choices.len()];
        let rhs0 = if case.is_multiple_of(2) {
            0
        } else {
            tiny_choices[next_u64() as usize % tiny_choices.len()]
        };
        let mut rows_i: Vec<(Vec<(usize, i128)>, i128)> =
            vec![(vec![(0, big_i), (1, -big_i), (2, t2)], rhs0)];
        for _ in 1..m {
            let mut terms = Vec::new();
            for j in 0..n {
                if (next_u64() % 10) < 7 {
                    let raw = i128::from(next_u64() % 7) - 3;
                    let c = if raw == 0 {
                        -1
                    } else if j == 0 && raw > 0 {
                        -raw
                    } else {
                        raw
                    };
                    terms.push((j, c * scale_i));
                }
            }
            if terms.is_empty() {
                terms.push((0, -scale_i));
            }
            rows_i.push((terms, (i128::from(next_u64() % 6) - 2) * scale_i));
        }
        let best = exact_i128_opt(n, &objs, &rows_i);
        let vars = (0..n)
            .map(|j| bin(&format!("x{j}"), objs[j] as f64 / scale_i as f64))
            .collect();
        let rows = rows_i
            .iter()
            .enumerate()
            .map(|(r, (terms, rhs))| {
                let cols: Vec<u32> = terms.iter().map(|&(j, _)| j as u32).collect();
                let vals: Vec<f64> = terms
                    .iter()
                    .map(|&(_, c)| c as f64 / scale_i as f64)
                    .collect();
                le_row(&format!("r{r}"), &cols, &vals, *rhs as f64 / scale_i as f64)
            })
            .collect();
        (
            MipProblem::new(
                format!("adv_{case}"),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                vars,
                rows,
            ),
            best,
        )
    }

    #[test]
    fn scaled_cancellation_differential_matches_exact_i128_enumeration() {
        let scale_i: i128 = 10_000;
        let mut seed: u64 = 0x5EED_CA11_D0A1;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };
        let mut solved_exact = 0usize;
        for case in 0..40usize {
            let (prob, best) = build_scaled_case(case, scale_i, &mut next_u64);
            let n = prob.num_vars();
            match best {
                None => {
                    let out = solve_mip(&prob, &SolveConfig::default());
                    assert!(matches!(
                        out.stats.status,
                        SolveStatus::Infeasible | SolveStatus::Unknown
                    ));
                    if out.stats.status == SolveStatus::Infeasible {
                        solved_exact += 1;
                    }
                }
                Some((opt_i, mask)) => {
                    let vals: Vec<f64> = (0..n)
                        .map(|j| f64::from(u8::from(((mask >> j) & 1) != 0)))
                        .collect();
                    let out = solve_mip(
                        &prob,
                        &SolveConfig {
                            debug_solution: Some(DebugSolution::new(vals, 1e-6)),
                            ..SolveConfig::default()
                        },
                    );
                    let opt_f = opt_i as f64 / scale_i as f64;
                    match out.stats.status {
                        SolveStatus::Optimal => {
                            assert!(
                                (out.stats.primal_bound.unwrap_or(f64::NAN) - opt_f).abs() <= 1e-6
                            );
                            solved_exact += 1;
                        }
                        SolveStatus::Unknown => {
                            if let Some(db) = out.stats.dual_bound {
                                assert!(db <= opt_f + 1e-6 * (1.0 + opt_f.abs()));
                            }
                            if let Some(pb) = out.stats.primal_bound {
                                assert!(pb >= opt_f - 1e-6 * (1.0 + opt_f.abs()));
                            }
                        }
                        SolveStatus::Infeasible
                        | SolveStatus::Unbounded
                        | SolveStatus::TimeLimit
                        | SolveStatus::NodeLimit
                        | SolveStatus::IterationLimit
                        | SolveStatus::WorkLimit
                        | SolveStatus::Interrupted => {
                            assert_eq!(
                                out.stats.status,
                                SolveStatus::Optimal,
                                "case {case}: unsound status for opt {opt_f}"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            solved_exact >= 35,
            "expected >= 35/40 exact solves, got {solved_exact}"
        );
    }
}
