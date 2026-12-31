//! Bounded conservative FBBT and binary-implication propagation engine for `paired_probe`.

use crate::budget::Budget;
use crate::presolve::BOUND_TOL;
use crate::presolve::state::{PresolveState, compute_row_activity, implied_var_bounds};
use crate::problem::VarType;
use crate::row_activity::row_activity_contradicts;
use std::collections::VecDeque;

const MAX_PROBE_ROW_LEN: usize = 256;
const MAX_IMPL_DEGREE: usize = 128;
const MAX_PAIR_POPS: usize = 400;
const MAX_PAIR_NZ: usize = 25_000;
const MAX_TOTAL_PAIR_POPS: usize = 60_000;
const MAX_TOTAL_PAIR_NZ: usize = 1_200_000;
const MAX_TOTAL_PAIRS_PROBED: usize = 512;
const MAX_SAFE_COEFF: f64 = 1e9;
const MAX_SAFE_BOUND: f64 = 1e9;
const CONTRA_BOUND_TOL: f64 = 1e-5;

pub(super) struct PairedProbeWork {
    col_rows: Vec<Vec<(u32, bool)>>,
    row_has_lhs: Vec<bool>,
    row_has_rhs: Vec<bool>,
    row_safe: Vec<bool>,
    pub(super) impl_adj: Vec<Vec<u32>>,
    lit_queue: VecDeque<u32>,
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    touched_mark: Vec<u32>,
    stamp: u32,
    undo: Vec<(usize, f64, f64)>,
    total_pops: usize,
    total_nz: usize,
    pub(super) total_probed: usize,
}

#[inline]
pub(super) const fn bin_lit(col: usize, val: bool) -> u32 {
    ((col as u32) << 1) | (val as u32)
}

impl PairedProbeWork {
    pub(super) fn build(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let n = st.num_vars();
        let m = st.active_rows.len();
        let mut col_rows: Vec<Vec<(u32, bool)>> = vec![Vec::new(); n];
        let mut row_has_lhs = vec![false; m];
        let mut row_has_rhs = vec![false; m];
        let mut row_safe = vec![false; m];
        let mut seen = vec![0u32; n];
        let mut seen_stamp = 0u32;

        for i in 0..m {
            if i.is_multiple_of(8192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.active_rows[i] || st.row_cols[i].len() > MAX_PROBE_ROW_LEN {
                continue;
            }
            let lhs = st.row_lhs[i];
            let rhs = st.row_rhs[i];
            if (!lhs.is_finite() && !rhs.is_finite())
                || (lhs.is_finite() && lhs.abs() > 1e12)
                || (rhs.is_finite() && rhs.abs() > 1e12)
            {
                continue;
            }
            seen_stamp = seen_stamp.wrapping_add(1);
            if seen_stamp == 0 {
                seen.fill(0);
                seen_stamp = 1;
            }
            let mut safe = true;
            for (&c, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
                if a == 0.0 {
                    continue;
                }
                if st.substituted[c]
                    || seen[c] == seen_stamp
                    || !a.is_finite()
                    || a.abs() > MAX_SAFE_COEFF
                    || a.abs() < 1e-9
                    || (st.lb[c].is_finite() && st.lb[c].abs() > MAX_SAFE_BOUND)
                    || (st.ub[c].is_finite() && st.ub[c].abs() > MAX_SAFE_BOUND)
                {
                    safe = false;
                    break;
                }
                seen[c] = seen_stamp;
            }
            if !safe {
                continue;
            }
            row_safe[i] = true;
            row_has_lhs[i] = lhs.is_finite();
            row_has_rhs[i] = rhs.is_finite();
            let r_u32 = i as u32;
            for (&c, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
                if a.abs() > 1e-12 && !st.substituted[c] {
                    col_rows[c].push((r_u32, a > 0.0));
                }
            }
        }

        let mut work = Self {
            col_rows,
            row_has_lhs,
            row_has_rhs,
            row_safe,
            impl_adj: vec![Vec::new(); n.saturating_mul(2)],
            lit_queue: VecDeque::new(),
            queue: VecDeque::new(),
            in_queue: vec![false; m],
            touched_mark: vec![0; n],
            stamp: 1,
            undo: Vec::new(),
            total_pops: 0,
            total_nz: 0,
            total_probed: 0,
        };
        for &(c0, v0, c1, v1) in st
            .orig_conflicts
            .iter()
            .chain(&st.impl_conflicts)
            .chain(&st.clique_conflicts)
        {
            if c0 < n && c1 < n && c0 != c1 {
                work.add_implication(c0, v0, c1, !v1);
            }
        }
        Some(work)
    }

    pub(super) fn add_implication(&mut self, c0: usize, v0: bool, c1: usize, v1: bool) {
        if c0 == c1 {
            return;
        }
        let push_edge = |adj: &mut Vec<Vec<u32>>, from: u32, to: u32| {
            let list = &mut adj[from as usize];
            if list.len() < MAX_IMPL_DEGREE && !list.contains(&to) {
                list.push(to);
            }
        };
        push_edge(&mut self.impl_adj, bin_lit(c0, v0), bin_lit(c1, v1));
        push_edge(&mut self.impl_adj, bin_lit(c1, !v1), bin_lit(c0, !v0));
    }

    #[inline]
    pub(super) fn already_conflicts_11(&self, a: usize, b: usize) -> bool {
        self.impl_adj[bin_lit(a, true) as usize].contains(&bin_lit(b, false))
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.touched_mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    #[inline]
    pub(super) fn budget_exhausted(&self) -> bool {
        self.total_pops >= MAX_TOTAL_PAIR_POPS
            || self.total_nz >= MAX_TOTAL_PAIR_NZ
            || self.total_probed >= MAX_TOTAL_PAIRS_PROBED
    }
}

fn enqueue_directional(
    work: &mut PairedProbeWork,
    col: usize,
    dirs: (bool, bool),
    skip_row: usize,
) {
    let (lb_up, ub_dn) = dirs;
    for &(r_u32, pos_coeff) in &work.col_rows[col] {
        let r = r_u32 as usize;
        if r == skip_row || work.in_queue[r] || !work.row_safe[r] {
            continue;
        }
        let can_tighten = (lb_up
            && ((pos_coeff && work.row_has_rhs[r]) || (!pos_coeff && work.row_has_lhs[r])))
            || (ub_dn
                && ((pos_coeff && work.row_has_lhs[r]) || (!pos_coeff && work.row_has_rhs[r])));
        if can_tighten {
            work.in_queue[r] = true;
            work.queue.push_back(r);
        }
    }
}

fn drain_pair_impls(
    st: &mut PresolveState<'_>,
    work: &mut PairedProbeWork,
    stamp: u32,
    nz_scanned: &mut usize,
) -> bool {
    while let Some(lit) = work.lit_queue.pop_front() {
        let adj_len = work.impl_adj[lit as usize].len();
        *nz_scanned += adj_len;
        for idx in 0..adj_len {
            let to_lit = work.impl_adj[lit as usize][idx];
            let tc = (to_lit >> 1) as usize;
            if st.var_types[tc] != VarType::Binary || st.substituted[tc] {
                continue;
            }
            let tv = if (to_lit & 1) != 0 { 1.0 } else { 0.0 };
            if st.lb[tc] > tv + CONTRA_BOUND_TOL || st.ub[tc] < tv - CONTRA_BOUND_TOL {
                return false;
            }
            let lb_up = tv > st.lb[tc] + BOUND_TOL;
            let ub_dn = tv < st.ub[tc] - BOUND_TOL;
            if lb_up || ub_dn {
                if work.touched_mark[tc] != stamp {
                    work.touched_mark[tc] = stamp;
                    work.undo.push((tc, st.lb[tc], st.ub[tc]));
                }
                st.lb[tc] = tv;
                st.ub[tc] = tv;
                work.lit_queue.push_back(to_lit);
                enqueue_directional(work, tc, (lb_up, ub_dn), usize::MAX);
            }
        }
    }
    true
}

/// Temporarily assumes `x_a = 1 && x_b = 1`, runs conservative FBBT + implications, restores
/// bounds unconditionally, and returns `true` iff a verified contradiction was found.
pub(super) fn probe_pair_both_one(
    st: &mut PresolveState<'_>,
    work: &mut PairedProbeWork,
    a: usize,
    b: usize,
) -> bool {
    work.undo.clear();
    work.queue.clear();
    work.lit_queue.clear();
    let stamp = work.next_stamp();
    work.touched_mark[a] = stamp;
    work.undo.push((a, st.lb[a], st.ub[a]));
    st.lb[a] = 1.0;
    work.touched_mark[b] = stamp;
    work.undo.push((b, st.lb[b], st.ub[b]));
    st.lb[b] = 1.0;

    enqueue_directional(work, a, (true, false), usize::MAX);
    enqueue_directional(work, b, (true, false), usize::MAX);
    work.lit_queue.push_back(bin_lit(a, true));
    work.lit_queue.push_back(bin_lit(b, true));

    let max_pops = MAX_TOTAL_PAIR_POPS
        .saturating_sub(work.total_pops)
        .min(MAX_PAIR_POPS);
    let max_nz = MAX_TOTAL_PAIR_NZ
        .saturating_sub(work.total_nz)
        .min(MAX_PAIR_NZ);

    let mut contradiction = false;
    let mut pops = 0usize;
    let mut nz_scanned = 0usize;

    loop {
        if !drain_pair_impls(st, work, stamp, &mut nz_scanned) {
            contradiction = true;
            break;
        }
        let Some(i) = work.queue.pop_front() else {
            break;
        };
        work.in_queue[i] = false;
        pops += 1;
        nz_scanned += st.row_cols[i].len();
        if pops > max_pops || nz_scanned > max_nz {
            break;
        }

        if row_activity_contradicts(
            &st.row_cols[i],
            &st.row_vals[i],
            &st.lb,
            &st.ub,
            st.row_lhs[i],
            st.row_rhs[i],
        ) {
            contradiction = true;
            break;
        }

        let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        if act.inf_min > 1 && act.inf_max > 1 {
            continue;
        }
        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            let coeff = st.row_vals[i][idx];
            if coeff.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(st.var_types[j], act, lhs, rhs, coeff, st.lb[j], st.ub[j])
            {
                if eff_l > eff_u + CONTRA_BOUND_TOL {
                    contradiction = true;
                    break;
                }
                if eff_l > eff_u {
                    continue;
                }
                let lb_up = eff_l > st.lb[j] + BOUND_TOL;
                let ub_dn = eff_u < st.ub[j] - BOUND_TOL;
                if work.touched_mark[j] != stamp {
                    work.touched_mark[j] = stamp;
                    work.undo.push((j, st.lb[j], st.ub[j]));
                }
                st.lb[j] = eff_l;
                st.ub[j] = eff_u;
                if st.var_types[j] == VarType::Binary && (eff_u - eff_l).abs() <= BOUND_TOL {
                    work.lit_queue.push_back(bin_lit(j, eff_l > 0.5));
                }
                enqueue_directional(work, j, (lb_up, ub_dn), i);
            }
        }
        if contradiction {
            break;
        }
    }

    while let Some(r) = work.queue.pop_front() {
        work.in_queue[r] = false;
    }
    work.lit_queue.clear();
    for &(col, ol, ou) in work.undo.iter().rev() {
        st.lb[col] = ol;
        st.ub[col] = ou;
    }
    work.total_pops += pops;
    work.total_nz += nz_scanned;
    crate::work::add((pops + nz_scanned).max(1) as u64);
    contradiction
}
