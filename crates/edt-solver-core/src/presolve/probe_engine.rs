//! Shared binary-probing FBBT/implication propagation engine and row extractors
//! used across single-variable, paired demand-row, and set-partitioning probing.

use crate::budget::Budget;
use crate::conflict_graph::BinLit;
use crate::index::ColIdx;
use crate::presolve::state::{
    PresolveState, RowActivity, bin_lit, compute_row_activity, implied_var_bounds, next_stamp,
};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;
use crate::row_activity::row_activity_contradicts;
use std::collections::VecDeque;

pub(super) const MAX_PROBE_ROW_LEN: usize = 256;
pub(super) const MAX_ROW_COEFF_MAG: f64 = 1e12;
const MAX_IMPL_DEGREE: usize = 128;
const MAX_SAFE_COEFF: f64 = 1e9;
const MAX_SAFE_BOUND: f64 = 1e9;
const CONTRA_BOUND_TOL: f64 = 1e-5;
const MAX_GROUPS_PER_COL: usize = 4;
const SIDE_LHS: u8 = 1;
const SIDE_RHS: u8 = 2;

#[derive(Default)]
pub(super) struct StampBuf {
    pub(super) marks: Vec<u32>,
    stamp: u32,
}

impl StampBuf {
    pub(super) fn new(len: usize) -> Self {
        Self {
            marks: vec![0; len],
            stamp: 1,
        }
    }

    #[inline]
    pub(super) fn next(&mut self) -> u32 {
        next_stamp(&mut self.stamp, &mut self.marks)
    }
}

#[inline]
pub(super) fn check_var_paranoia(
    st: &PresolveState<'_>,
    col: usize,
    lb: f64,
    ub: f64,
    label: &str,
) {
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(col as u32), lb, ub, label);
    }
}

#[inline]
pub(super) fn apply_var_bound(
    st: &mut PresolveState<'_>,
    col: usize,
    nl: f64,
    nu: f64,
    label: &str,
) {
    check_var_paranoia(st, col, nl, nu, label);
    st.lb[col] = nl;
    st.ub[col] = nu;
    st.stats.bounds_tightened += 1;
}

#[inline]
pub(super) fn is_unfixed_bin01_int(st: &PresolveState<'_>, j: usize) -> bool {
    !st.substituted[j]
        && !st.is_fixed(j)
        && matches!(st.var_types[j], VarType::Binary | VarType::Integer)
        && st.lb[j].abs() <= BOUND_TOL
        && (st.ub[j] - 1.0).abs() <= BOUND_TOL
}

#[inline]
pub(super) fn all_conflicts<'a>(
    st: &'a PresolveState<'_>,
) -> impl Iterator<Item = (usize, bool, usize, bool)> + 'a {
    st.orig_conflicts
        .iter()
        .chain(&st.impl_conflicts)
        .chain(&st.clique_conflicts)
        .copied()
}

pub(super) fn restore_undo(undo: &[(usize, f64, f64)], lb: &mut [f64], ub: &mut [f64]) {
    for &(col, ol, ou) in undo.iter().rev() {
        lb[col] = ol;
        ub[col] = ou;
    }
}

pub(super) fn merge_row_terms(
    st: &PresolveState<'_>,
    row: usize,
    out: &mut Vec<(usize, f64)>,
) -> bool {
    out.clear();
    let mut sorted = true;
    for (&c, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] || !a.is_finite() {
            return false;
        }
        sorted &= out.last().is_none_or(|&(prev, _)| c > prev);
        out.push((c, a));
    }
    if !sorted && out.len() >= 2 {
        out.sort_unstable_by_key(|&(c, _)| c);
        let mut w = 0usize;
        for idx in 0..out.len() {
            let (c, a) = out[idx];
            if w > 0 && out[w - 1].0 == c {
                out[w - 1].1 += a;
                w -= usize::from(out[w - 1].1 == 0.0);
            } else {
                out[w] = (c, a);
                w += 1;
            }
        }
        out.truncate(w);
    }
    out.len() >= 2
}

pub(super) fn extract_sp_eq_lits(
    st: &PresolveState<'_>,
    row: usize,
    row_buf: &mut Vec<(usize, f64)>,
    bin_buf: &mut Vec<(usize, f64)>,
) -> Option<Vec<BinLit>> {
    if !merge_row_terms(st, row, row_buf) {
        return None;
    }
    bin_buf.clear();
    let (mut shift, mut fixed_scale, mut fixed_unc) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &(c, a) in row_buf.iter() {
        if st.is_fixed(c) {
            let fv = st.fixed_val(c);
            let t = a * fv;
            if !t.is_finite() {
                return None;
            }
            shift += t;
            fixed_scale += t.abs() + a.abs();
            fixed_unc += a.abs() * (st.ub[c] - fv).abs().max((st.lb[c] - fv).abs());
        } else if is_unfixed_bin01_int(st, c) {
            bin_buf.push((c, a));
        } else {
            return None;
        }
    }
    let (eff_rhs, row_span, scale) = (
        st.row_rhs[row] - shift,
        (st.row_rhs[row] - st.row_lhs[row]).abs(),
        bin_buf.first()?.1.abs(),
    );
    let coeff_tol = 1e-8 * scale;
    if bin_buf.len() < 2
        || !eff_rhs.is_finite()
        || !row_span.is_finite()
        || !fixed_unc.is_finite()
        || !(1e-9..=MAX_ROW_COEFF_MAG).contains(&scale)
        || bin_buf
            .iter()
            .any(|&(_, a)| (a.abs() - scale).abs() > coeff_tol)
    {
        return None;
    }
    let norm_rhs: f64 = eff_rhs + bin_buf.iter().map(|&(_, a)| (-a).max(0.0)).sum::<f64>();
    let rhs_tol = 1e-8 * (scale + fixed_scale + eff_rhs.abs().max(norm_rhs.abs()))
        + fixed_unc
        + row_span
        + (bin_buf.len() as f64) * coeff_tol;
    if !rhs_tol.is_finite() || rhs_tol >= 1e-4 * scale {
        return None;
    }
    let flip = if (norm_rhs - scale).abs() <= rhs_tol {
        false
    } else if (norm_rhs - (bin_buf.len() as f64 - 1.0) * scale).abs() <= rhs_tol {
        true
    } else {
        return None;
    };
    Some(
        bin_buf
            .iter()
            .map(|&(c, a)| BinLit::from_val(c, (a > 0.0) ^ flip))
            .collect(),
    )
}

#[derive(Default)]
struct OneOfIndex {
    groups: Vec<Vec<usize>>,
    col_groups: Vec<Vec<u32>>,
    member_marks: StampBuf,
    cand_buf: Vec<usize>,
}

impl OneOfIndex {
    fn new(n: usize) -> Self {
        Self {
            groups: Vec::new(),
            col_groups: vec![Vec::new(); n],
            member_marks: StampBuf::new(n),
            cand_buf: Vec::new(),
        }
    }

    fn try_add_row(
        &mut self,
        st: &PresolveState<'_>,
        row: usize,
        row_buf: &mut Vec<(usize, f64)>,
        bin_buf: &mut Vec<(usize, f64)>,
    ) {
        if !st.is_eq_row(row, 1e-12) || st.row_cols[row].len() < 2 {
            return;
        }
        let Some(lits) = extract_sp_eq_lits(st, row, row_buf, bin_buf) else {
            return;
        };
        if !lits
            .iter()
            .all(|l| !l.is_neg() && st.var_types[l.col()] == VarType::Binary)
        {
            return;
        }
        let gid = self.groups.len() as u32;
        let members: Vec<usize> = lits.into_iter().map(BinLit::col).collect();
        for &c in &members {
            if self.col_groups[c].len() < MAX_GROUPS_PER_COL {
                self.col_groups[c].push(gid);
            }
        }
        self.groups.push(members);
    }

    fn propagate_row(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        act: RowActivity,
        fix_zero: &mut impl FnMut(&mut PresolveState<'_>, usize),
    ) -> bool {
        [
            (st.row_rhs[row], act.inf_min, act.fin_min, 1.0_f64),
            (st.row_lhs[row], act.inf_max, act.fin_max, -1.0_f64),
        ]
        .into_iter()
        .all(|(bound, inf, base, sign)| {
            !bound.is_finite()
                || inf != 0
                || self.propagate_one_side(st, row, (base, bound, sign), fix_zero)
        })
    }

    fn propagate_one_side(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        side: (f64, f64, f64),
        fix_zero: &mut impl FnMut(&mut PresolveState<'_>, usize),
    ) -> bool {
        let (base_act, bound, sign) = side;
        self.cand_buf.clear();
        let mut relax_sum = 0.0_f64;
        for (&c, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
            if a * sign >= -1e-12
                || st.var_types[c] != VarType::Binary
                || st.ub[c] - st.lb[c] <= BOUND_TOL
            {
                continue;
            }
            if self.col_groups[c].is_empty() {
                return true;
            }
            relax_sum += a.abs();
            self.cand_buf.push(c);
        }
        let scale = 1.0_f64.max(bound.abs()).max(relax_sum);
        if self.cand_buf.len() < 2 || (base_act - bound) * sign + relax_sum <= FEAS_TOL * scale {
            return true;
        }
        let Some(gid) = self.col_groups[self.cand_buf[0]]
            .iter()
            .copied()
            .find(|&g| {
                self.cand_buf[1..]
                    .iter()
                    .all(|&c| self.col_groups[c].contains(&g))
            })
            .map(|g| g as usize)
            .filter(|&gid| self.cand_buf.len() < self.groups[gid].len())
        else {
            return true;
        };
        let mark = self.member_marks.next();
        for &c in &self.cand_buf {
            self.member_marks.marks[c] = mark;
        }
        for idx in 0..self.groups[gid].len() {
            let q = self.groups[gid][idx];
            if self.member_marks.marks[q] == mark {
                continue;
            }
            if st.lb[q] > BOUND_TOL {
                return false;
            }
            if st.ub[q] > BOUND_TOL {
                fix_zero(st, q);
            }
        }
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProbeMode {
    Standard,
    SafePaired,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ProbeTotals {
    pub(super) pops: usize,
    pub(super) nz: usize,
}

pub(super) struct ProbeEngine {
    pub(super) col_rows: Vec<Vec<(u32, bool)>>,
    row_sides: Vec<u8>,
    one_of: OneOfIndex,
    pub(super) impl_adj: Vec<Vec<u32>>,
    lit_queue: VecDeque<u32>,
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    pub(super) col_marks: StampBuf,
    pub(super) row_marks: StampBuf,
    mode: ProbeMode,
    pub(super) totals: ProbeTotals,
}

fn is_safe_paired_row(st: &PresolveState<'_>, row: usize, seen: &mut StampBuf) -> bool {
    let (lhs, rhs) = (st.row_lhs[row], st.row_rhs[row]);
    if (lhs.is_finite() && lhs.abs() > MAX_ROW_COEFF_MAG)
        || (rhs.is_finite() && rhs.abs() > MAX_ROW_COEFF_MAG)
    {
        return false;
    }
    let st_id = seen.next();
    st.row_cols[row]
        .iter()
        .zip(&st.row_vals[row])
        .all(|(&c, &a)| {
            a == 0.0
                || (!st.substituted[c]
                    && std::mem::replace(&mut seen.marks[c], st_id) != st_id
                    && a.is_finite()
                    && (1e-9..=MAX_SAFE_COEFF).contains(&a.abs())
                    && (!st.lb[c].is_finite() || st.lb[c].abs() <= MAX_SAFE_BOUND)
                    && (!st.ub[c].is_finite() || st.ub[c].abs() <= MAX_SAFE_BOUND))
        })
}

fn check_row_activity(st: &PresolveState<'_>, i: usize, safe: bool) -> Option<RowActivity> {
    if safe
        && row_activity_contradicts(
            &st.row_cols[i],
            &st.row_vals[i],
            &st.lb,
            &st.ub,
            st.row_lhs[i],
            st.row_rhs[i],
        )
    {
        return None;
    }
    let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
    (!safe
        && ((act.inf_min == 0 && act.fin_min > st.row_rhs[i] + FEAS_TOL)
            || (act.inf_max == 0 && act.fin_max < st.row_lhs[i] - FEAS_TOL)))
        .then_some(())
        .map_or(Some(act), |()| None)
}

impl ProbeEngine {
    pub(super) fn build(st: &PresolveState<'_>, budget: Budget, mode: ProbeMode) -> Option<Self> {
        let (n, m) = (st.num_vars(), st.active_rows.len());
        let (mut col_rows, mut row_sides) = (vec![Vec::new(); n], vec![0u8; m]);
        let mut seen = StampBuf::new(if mode == ProbeMode::SafePaired { n } else { 0 });
        let mut one_of = if mode == ProbeMode::Standard {
            OneOfIndex::new(n)
        } else {
            OneOfIndex::default()
        };
        let (mut row_buf, mut bin_buf) = (Vec::new(), Vec::new());

        for i in 0..m {
            if i.is_multiple_of(8_192) && budget.is_stopped() {
                return None;
            }
            let sides = (u8::from(st.row_lhs[i].is_finite()) * SIDE_LHS)
                | (u8::from(st.row_rhs[i].is_finite()) * SIDE_RHS);
            if !st.active_rows[i]
                || st.row_cols[i].len() > MAX_PROBE_ROW_LEN
                || sides == 0
                || (mode == ProbeMode::SafePaired && !is_safe_paired_row(st, i, &mut seen))
            {
                continue;
            }
            row_sides[i] = sides;
            for (&c, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
                if a.abs() > 1e-12 && !st.substituted[c] {
                    col_rows[c].push((i as u32, a > 0.0));
                }
            }
            if mode == ProbeMode::Standard {
                one_of.try_add_row(st, i, &mut row_buf, &mut bin_buf);
            }
        }
        let mut eng = Self {
            col_rows,
            row_sides,
            one_of,
            impl_adj: vec![Vec::new(); n.saturating_mul(2)],
            lit_queue: VecDeque::new(),
            queue: VecDeque::new(),
            in_queue: vec![false; m],
            col_marks: StampBuf::new(n),
            row_marks: StampBuf::new(m),
            mode,
            totals: ProbeTotals::default(),
        };
        for (c0, v0, c1, v1) in all_conflicts(st) {
            if c0 < n && c1 < n && c0 != c1 {
                eng.add_lit_implication(BinLit::from_val(c0, v0), BinLit::from_val(c1, !v1));
            }
        }
        Some(eng)
    }

    pub(super) fn add_lit_implication(&mut self, from: BinLit, to: BinLit) {
        let (c0, v0, c1, v1) = (from.col(), from.val(), to.col(), to.val());
        if c0 == c1 {
            return;
        }
        for (src, dst) in [
            (bin_lit(c0, v0), bin_lit(c1, v1)),
            (bin_lit(c1, !v1), bin_lit(c0, !v0)),
        ] {
            let list = &mut self.impl_adj[src as usize];
            if list.len() < MAX_IMPL_DEGREE && !list.contains(&dst) {
                list.push(dst);
            }
        }
    }

    pub(super) fn add_implication(&mut self, c0: usize, v0: bool, c1: usize, v1: bool) {
        self.add_lit_implication(BinLit::from_val(c0, v0), BinLit::from_val(c1, v1));
    }

    #[inline]
    pub(super) fn already_conflicts_11(&self, a: usize, b: usize) -> bool {
        self.impl_adj[bin_lit(a, true) as usize].contains(&bin_lit(b, false))
    }

    fn enqueue_directional(
        &mut self,
        col: usize,
        dirs: (bool, bool),
        skip_row: usize,
        mark_stamp: Option<u32>,
    ) {
        let (lb_up, ub_dn) = dirs;
        for &(r_u32, pos) in &self.col_rows[col] {
            let r = r_u32 as usize;
            if let Some(st_id) = mark_stamp {
                self.row_marks.marks[r] = st_id;
            }
            let sides = self.row_sides[r];
            let (has_l, has_r) = ((sides & SIDE_LHS) != 0, (sides & SIDE_RHS) != 0);
            if r != skip_row
                && !self.in_queue[r]
                && ((lb_up && ((pos && has_r) || (!pos && has_l)))
                    || (ub_dn && ((pos && has_l) || (!pos && has_r))))
            {
                self.in_queue[r] = true;
                self.queue.push_back(r);
            }
        }
    }

    fn tighten_col(
        &mut self,
        st: &mut PresolveState<'_>,
        undo: &mut Vec<(usize, f64, f64)>,
        stamps: (u32, Option<u32>),
        update: (usize, f64, f64),
        skip_row: usize,
    ) {
        let (col, nl, nu) = update;
        let dirs = (nl > st.lb[col] + BOUND_TOL, nu < st.ub[col] - BOUND_TOL);
        if std::mem::replace(&mut self.col_marks.marks[col], stamps.0) != stamps.0 {
            undo.push((col, st.lb[col], st.ub[col]));
        }
        st.lb[col] = nl;
        st.ub[col] = nu;
        if st.var_types[col] == VarType::Binary && (nu - nl).abs() <= BOUND_TOL {
            self.lit_queue.push_back(bin_lit(col, nl > 0.5));
        }
        self.enqueue_directional(col, dirs, skip_row, stamps.1);
    }

    fn drain_impls(
        &mut self,
        st: &mut PresolveState<'_>,
        undo: &mut Vec<(usize, f64, f64)>,
        stamps: (u32, Option<u32>),
        nz_scanned: &mut usize,
    ) -> bool {
        let contra_tol = if self.mode == ProbeMode::SafePaired {
            CONTRA_BOUND_TOL
        } else {
            BOUND_TOL
        };
        while let Some(lit) = self.lit_queue.pop_front() {
            let adj_len = self.impl_adj[lit as usize].len();
            *nz_scanned += adj_len;
            for idx in 0..adj_len {
                let to_lit = self.impl_adj[lit as usize][idx];
                let tc = (to_lit >> 1) as usize;
                if st.var_types[tc] != VarType::Binary || st.substituted[tc] {
                    continue;
                }
                let tv = f64::from(to_lit & 1);
                if st.lb[tc] > tv + contra_tol || st.ub[tc] < tv - contra_tol {
                    return false;
                }
                if tv > st.lb[tc] + BOUND_TOL || tv < st.ub[tc] - BOUND_TOL {
                    self.tighten_col(st, undo, stamps, (tc, tv, tv), usize::MAX);
                }
            }
        }
        true
    }

    fn propagate_row_bounds(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        act: RowActivity,
        undo: &mut Vec<(usize, f64, f64)>,
        stamps: (u32, Option<u32>),
    ) -> bool {
        let safe = self.mode == ProbeMode::SafePaired;
        let contra_tol = if safe { CONTRA_BOUND_TOL } else { BOUND_TOL };
        let (lhs, rhs) = (st.row_lhs[row], st.row_rhs[row]);
        for idx in 0..st.row_cols[row].len() {
            let (j, a) = (st.row_cols[row][idx], st.row_vals[row][idx]);
            if a.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(st.var_types[j], act, lhs, rhs, a, st.lb[j], st.ub[j])
            {
                if eff_l > eff_u + contra_tol {
                    return false;
                }
                if !safe || eff_l <= eff_u {
                    self.tighten_col(st, undo, stamps, (j, eff_l, eff_u), row);
                }
            }
        }
        true
    }

    pub(super) fn propagate_seeds(
        &mut self,
        st: &mut PresolveState<'_>,
        seeds: &[(usize, bool)],
        undo: &mut Vec<(usize, f64, f64)>,
        limits: (usize, usize, bool),
    ) -> (bool, u32, u32) {
        let (max_pops, max_nz, track_rows) = limits;
        undo.clear();
        self.queue.clear();
        self.lit_queue.clear();
        let col_stamp = self.col_marks.next();
        let row_stamp = track_rows.then(|| self.row_marks.next());
        let stamps = (col_stamp, row_stamp);
        let mut feasible = true;
        for &(col, val) in seeds {
            let (nl, nu) = if val {
                (st.lb[col].max(1.0), st.ub[col])
            } else {
                (st.lb[col], st.ub[col].min(0.0))
            };
            if nl > nu + BOUND_TOL {
                feasible = false;
                break;
            }
            self.tighten_col(st, undo, (col_stamp, None), (col, nl, nu), usize::MAX);
        }

        let safe = self.mode == ProbeMode::SafePaired;
        let (mut pops, mut nz_scanned) = (0usize, 0usize);
        while feasible {
            if !self.drain_impls(st, undo, stamps, &mut nz_scanned) {
                feasible = false;
                break;
            }
            let Some(i) = self.queue.pop_front() else {
                break;
            };
            self.in_queue[i] = false;
            pops += 1;
            nz_scanned += st.row_cols[i].len();
            if pops > max_pops || nz_scanned > max_nz {
                break;
            }
            let Some(act) = check_row_activity(st, i, safe) else {
                feasible = false;
                break;
            };
            if act.inf_min > 1 && act.inf_max > 1 {
                continue;
            }
            feasible = self.propagate_row_bounds(st, i, act, undo, stamps);
            if feasible && !self.one_of.groups.is_empty() {
                let mut one_of = std::mem::take(&mut self.one_of);
                feasible = one_of.propagate_row(st, i, act, &mut |s, q| {
                    self.tighten_col(s, undo, stamps, (q, 0.0, 0.0), i);
                });
                self.one_of = one_of;
            }
        }

        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        self.lit_queue.clear();
        self.totals.pops += pops;
        self.totals.nz += nz_scanned;
        crate::work::add((pops + nz_scanned).max(usize::from(safe)) as u64);
        (feasible, col_stamp, row_stamp.unwrap_or(0))
    }
}
