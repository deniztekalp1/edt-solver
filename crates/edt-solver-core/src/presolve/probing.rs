//! Budgeted deterministic root binary probing with one-of clique propagation,
//! probe lifting, and zero-fill-in affine substitutions.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{
    PassResult, PresolveState, RowActivity, bin_lit, compute_row_activity, implied_var_bounds,
    next_stamp,
};
use crate::presolve::{
    BOUND_TOL, FEAS_TOL, MAX_PROBE_ROW_POPS, MAX_PROBE_VARS, MAX_PROBING_CONFLICTS,
};
use crate::problem::VarType;
use std::collections::VecDeque;

const MAX_PROBE_ROW_LEN: usize = 256;
const MAX_PROBE_NONZEROS: usize = 4_000_000;
const MAX_CONSECUTIVE_MISSES: usize = 512;
const MAX_IMPL_DEGREE: usize = 128;
const MAX_BRANCH_POPS: usize = 800;
const MAX_BRANCH_NZ: usize = 60_000;
const MAX_ONEOF_ROW_LEN: usize = 256;
const MAX_GROUPS_PER_COL: usize = 4;

const SIDE_LHS: u8 = 1;
const SIDE_RHS: u8 = 2;

#[derive(Default)]
struct StampBuf {
    marks: Vec<u32>,
    stamp: u32,
}

impl StampBuf {
    fn new(len: usize) -> Self {
        Self {
            marks: vec![0; len],
            stamp: 1,
        }
    }

    #[inline]
    fn next(&mut self) -> u32 {
        next_stamp(&mut self.stamp, &mut self.marks)
    }
}

#[derive(Debug, Clone, Copy)]
struct ProbeLift {
    row: usize,
    pos: usize,
    is_le: bool,
    branch_one: bool,
    slack: f64,
}

#[derive(Default)]
struct OneOfIndex {
    groups: Vec<Vec<usize>>,
    col_groups: Vec<Vec<u32>>,
    member_marks: StampBuf,
    cand_buf: Vec<usize>,
}

impl OneOfIndex {
    fn build(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let n = st.num_vars();
        let (mut groups, mut col_groups) = (Vec::new(), vec![Vec::new(); n]);
        for i in 0..st.active_rows.len() {
            if i.is_multiple_of(8_192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.is_eq_row(i, 1e-12) || !(2..=MAX_ONEOF_ROW_LEN).contains(&st.row_cols[i].len()) {
                continue;
            }
            let (mut rhs_eff, mut members, mut sign, mut ok) =
                (st.row_rhs[i], Vec::new(), 0.0_f64, true);
            for (&c, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
                if a == 0.0 {
                    continue;
                }
                if st.substituted[c] {
                    ok = false;
                    break;
                }
                if st.is_fixed(c) {
                    rhs_eff -= a * st.fixed_val(c);
                    continue;
                }
                let s = if (a - 1.0).abs() <= 1e-12 {
                    1.0
                } else if (a + 1.0).abs() <= 1e-12 {
                    -1.0
                } else {
                    ok = false;
                    break;
                };
                if st.var_types[c] != VarType::Binary
                    || st.lb[c].abs() > BOUND_TOL
                    || (st.ub[c] - 1.0).abs() > BOUND_TOL
                    || (sign != 0.0 && (sign - s).abs() > 1e-12)
                {
                    ok = false;
                    break;
                }
                sign = s;
                members.push(c);
            }
            if ok && members.len() >= 2 && (rhs_eff * sign - 1.0).abs() <= 1e-12 {
                let gid = groups.len() as u32;
                for &c in &members {
                    if col_groups[c].len() < MAX_GROUPS_PER_COL {
                        col_groups[c].push(gid);
                    }
                }
                groups.push(members);
            }
        }
        Some(Self {
            groups,
            col_groups,
            member_marks: StampBuf::new(n),
            cand_buf: Vec::new(),
        })
    }

    fn propagate_row(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        act: RowActivity,
        fix_zero: &mut impl FnMut(&mut PresolveState<'_>, usize) -> bool,
    ) -> bool {
        let (rhs, lhs) = (st.row_rhs[row], st.row_lhs[row]);
        (!rhs.is_finite()
            || act.inf_min != 0
            || self.propagate_one_side(st, row, act.fin_min, rhs, true, fix_zero))
            && (!lhs.is_finite()
                || act.inf_max != 0
                || self.propagate_one_side(st, row, act.fin_max, lhs, false, fix_zero))
    }

    fn propagate_one_side(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        base_act: f64,
        bound: f64,
        is_le: bool,
        fix_zero: &mut impl FnMut(&mut PresolveState<'_>, usize) -> bool,
    ) -> bool {
        self.cand_buf.clear();
        let mut relax_sum = 0.0_f64;
        for (&c, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
            let matches_side = if is_le { a < -1e-12 } else { a > 1e-12 };
            if !matches_side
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
        if self.cand_buf.len() < 2 {
            return true;
        }
        let scale = 1.0_f64.max(bound.abs()).max(relax_sum);
        let forced = if is_le {
            base_act + relax_sum > bound + FEAS_TOL * scale
        } else {
            base_act - relax_sum < bound - FEAS_TOL * scale
        };
        if !forced {
            return true;
        }
        let Some(gid) = self.col_groups[self.cand_buf[0]]
            .iter()
            .copied()
            .find(|&gid| {
                self.cand_buf[1..]
                    .iter()
                    .all(|&c| self.col_groups[c].contains(&gid))
            })
            .map(|g| g as usize)
        else {
            return true;
        };
        if self.cand_buf.len() >= self.groups[gid].len() {
            return true;
        }
        let mark = self.member_marks.next();
        for &c in &self.cand_buf {
            self.member_marks.marks[c] = mark;
        }
        for idx in 0..self.groups[gid].len() {
            let q = self.groups[gid][idx];
            if self.member_marks.marks[q] == mark {
                continue;
            }
            if st.lb[q] > BOUND_TOL || (st.ub[q] > BOUND_TOL && !fix_zero(st, q)) {
                return false;
            }
        }
        true
    }
}

struct ProbeWork {
    col_rows: Vec<Vec<(u32, bool)>>,
    row_sides: Vec<u8>,
    one_of: OneOfIndex,
    impl_adj: Vec<Vec<u32>>,
    lit_queue: VecDeque<u32>,
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    col_marks: StampBuf,
    row_marks: StampBuf,
    undo: [Vec<(usize, f64, f64)>; 2],
    probed_subs: Vec<(usize, usize, f64, f64)>,
    totals: ProbeTotals,
}

#[derive(Debug, Clone, Copy, Default)]
struct ProbeTotals {
    pops: usize,
    nz: usize,
}

impl ProbeWork {
    fn new(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let (n, m) = (st.num_vars(), st.active_rows.len());
        let (mut col_rows, mut row_sides) = (vec![Vec::new(); n], vec![0u8; m]);
        for i in 0..m {
            if i.is_multiple_of(8_192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.active_rows[i] || st.row_cols[i].len() > MAX_PROBE_ROW_LEN {
                continue;
            }
            let sides = if st.row_lhs[i].is_finite() {
                SIDE_LHS
            } else {
                0
            } | if st.row_rhs[i].is_finite() {
                SIDE_RHS
            } else {
                0
            };
            if sides == 0 {
                continue;
            }
            row_sides[i] = sides;
            for (&c, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
                if a.abs() > 1e-12 && !st.substituted[c] {
                    col_rows[c].push((i as u32, a > 0.0));
                }
            }
        }
        let one_of = OneOfIndex::build(st, budget)?;
        let mut work = Self {
            col_rows,
            row_sides,
            one_of,
            impl_adj: vec![Vec::new(); n.saturating_mul(2)],
            lit_queue: VecDeque::new(),
            queue: VecDeque::new(),
            in_queue: vec![false; m],
            col_marks: StampBuf::new(n),
            row_marks: StampBuf::new(m),
            undo: [Vec::new(), Vec::new()],
            probed_subs: Vec::new(),
            totals: ProbeTotals::default(),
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

    fn add_implication(&mut self, c0: usize, v0: bool, c1: usize, v1: bool) {
        if c0 == c1 {
            return;
        }
        for (from, to) in [
            (bin_lit(c0, v0), bin_lit(c1, v1)),
            (bin_lit(c1, !v1), bin_lit(c0, !v0)),
        ] {
            let list = &mut self.impl_adj[from as usize];
            if list.len() < MAX_IMPL_DEGREE && !list.contains(&to) {
                list.push(to);
            }
        }
    }

    #[inline]
    fn record_undo(&mut self, branch: usize, stamp: u32, col: usize, lb: f64, ub: f64) {
        if self.col_marks.marks[col] != stamp {
            self.col_marks.marks[col] = stamp;
            self.undo[branch].push((col, lb, ub));
        }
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
            if r == skip_row || self.in_queue[r] {
                continue;
            }
            let (has_l, has_r) = (
                (self.row_sides[r] & SIDE_LHS) != 0,
                (self.row_sides[r] & SIDE_RHS) != 0,
            );
            if (lb_up && ((pos && has_r) || (!pos && has_l)))
                || (ub_dn && ((pos && has_l) || (!pos && has_r)))
            {
                self.in_queue[r] = true;
                self.queue.push_back(r);
            }
        }
    }
}

/// Pass G: Tentatively fixes high-degree binary variables to `0` and `1` to extract fixings,
/// common bound tightenings, lifts, substitutions, and 2-literal binary implications.
pub(super) fn run_binary_probing(
    st: &mut PresolveState<'_>,
    budget: Budget,
    cursor: &mut usize,
) -> PassResult {
    let n = st.num_vars();
    if n == 0 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let Some(mut work) = ProbeWork::new(st, budget) else {
        return PassResult::Unchanged;
    };
    let mut cands: Vec<(usize, usize)> = (0..n)
        .filter(|&j| {
            !st.substituted[j]
                && st.var_types[j] == VarType::Binary
                && (st.ub[j] - st.lb[j]) > 0.5
                && !work.col_rows[j].is_empty()
        })
        .map(|j| (j, work.col_rows[j].len()))
        .collect();
    if cands.is_empty() {
        return PassResult::Unchanged;
    }
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let (len, start) = (cands.len(), *cursor % cands.len());
    let (mut changed, mut consecutive_misses) = (false, 0usize);
    for step in 0..len.min(MAX_PROBE_VARS) {
        if work.totals.pops >= MAX_PROBE_ROW_POPS
            || work.totals.nz >= MAX_PROBE_NONZEROS
            || consecutive_misses >= MAX_CONSECUTIVE_MISSES
            || budget.is_time_exceeded()
        {
            break;
        }
        let idx = (start + step) % len;
        *cursor = (idx + 1) % len;
        let j = cands[idx].0;
        if (st.ub[j] - st.lb[j]) <= 0.5 {
            continue;
        }
        match probe_single_binary(st, &mut work, j) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => {
                changed = true;
                consecutive_misses = 0;
            }
            PassResult::Unchanged => consecutive_misses += 1,
        }
    }

    if !work.probed_subs.is_empty()
        && !budget.is_time_exceeded()
        && apply_probed_substitutions(st, &work.probed_subs, budget)
    {
        changed = true;
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn probe_single_binary(st: &mut PresolveState<'_>, work: &mut ProbeWork, j: usize) -> PassResult {
    work.undo[0].clear();
    let stamp0 = work.col_marks.next();
    work.record_undo(0, stamp0, j, st.lb[j], st.ub[j]);
    st.ub[j] = 0.0;
    let (feas0, row_stamp0) = probe_fbbt_step(st, work, j, stamp0, 0);

    let mut b0_bounds = Vec::with_capacity(work.undo[0].len());
    let mut lifts = Vec::new();
    if feas0 {
        for &(col, _, _) in &work.undo[0] {
            b0_bounds.push((col, st.lb[col], st.ub[col]));
        }
        if work.undo[0].len() > 1 {
            collect_probe_lifts(
                st,
                &work.col_rows[j],
                (&work.row_marks.marks, row_stamp0),
                (j, false),
                &mut lifts,
            );
        }
    }
    restore_undo(&work.undo[0], &mut st.lb, &mut st.ub);

    work.undo[1].clear();
    let stamp1 = work.col_marks.next();
    work.record_undo(1, stamp1, j, st.lb[j], st.ub[j]);
    st.lb[j] = 1.0;
    let (feas1, row_stamp1) = probe_fbbt_step(st, work, j, stamp1, 1);

    match (feas0, feas1) {
        (false, false) => {
            restore_undo(&work.undo[1], &mut st.lb, &mut st.ub);
            return PassResult::Infeasible;
        }
        (false, true) => {
            if let Some(dbg) = st.debug_sol.as_ref() {
                for &(col, _, _) in &work.undo[1] {
                    dbg.check_var_bound(
                        ColIdx(col as u32),
                        st.lb[col],
                        st.ub[col],
                        "presolve_probe_fix1",
                    );
                }
            }
            st.stats.probing_fixings += 1;
            st.stats.bounds_tightened += work.undo[1].len();
            return PassResult::Changed;
        }
        (true, false) => {
            restore_undo(&work.undo[1], &mut st.lb, &mut st.ub);
            for &(col, nl, nu) in &b0_bounds {
                if let Some(dbg) = st.debug_sol.as_ref() {
                    dbg.check_var_bound(ColIdx(col as u32), nl, nu, "presolve_probe_fix0");
                }
                st.lb[col] = nl;
                st.ub[col] = nu;
            }
            st.stats.probing_fixings += 1;
            st.stats.bounds_tightened += b0_bounds.len();
            return PassResult::Changed;
        }
        (true, true) => {}
    }

    if work.undo[1].len() > 1 {
        collect_probe_lifts(
            st,
            &work.col_rows[j],
            (&work.row_marks.marks, row_stamp1),
            (j, true),
            &mut lifts,
        );
    }
    extract_probing_implications(st, work, j, &b0_bounds);
    let common_updates = collect_common_and_probed_subs(st, work, j, stamp1, &b0_bounds);
    restore_undo(&work.undo[1], &mut st.lb, &mut st.ub);

    let mut changed = false;
    if !apply_common_probe_bounds(st, &common_updates).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    changed |= apply_probe_lifts(st, &lifts);
    PassResult::from_bool(changed)
}

fn apply_common_probe_bounds(
    st: &mut PresolveState<'_>,
    common_updates: &[(usize, f64, f64)],
) -> PassResult {
    let mut changed = false;
    for &(col, cl, cu) in common_updates {
        let imp_l = cl.is_finite()
            && (!st.lb[col].is_finite() || cl > st.lb[col] + 1e-7 * (1.0 + st.lb[col].abs()));
        let imp_u = cu.is_finite()
            && (!st.ub[col].is_finite() || cu < st.ub[col] - 1e-7 * (1.0 + st.ub[col].abs()));
        if imp_l || imp_u {
            let (eff_l, eff_u) = (
                if imp_l { cl } else { st.lb[col] },
                if imp_u { cu } else { st.ub[col] },
            );
            if eff_l > eff_u + BOUND_TOL {
                return PassResult::Infeasible;
            }
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(col as u32), eff_l, eff_u, "presolve_probe_common");
            }
            st.lb[col] = eff_l;
            st.ub[col] = eff_u;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn collect_common_and_probed_subs(
    st: &PresolveState<'_>,
    work: &mut ProbeWork,
    j: usize,
    stamp1: u32,
    b0_bounds: &[(usize, f64, f64)],
) -> Vec<(usize, f64, f64)> {
    let mut common_updates = Vec::new();
    for &(col, l0, u0) in b0_bounds {
        if col == j || work.col_marks.marks[col] != stamp1 {
            continue;
        }
        let (l1, u1) = (st.lb[col], st.ub[col]);
        common_updates.push((col, l0.min(l1), u0.max(u1)));
        if l0.is_finite()
            && u0.is_finite()
            && l1.is_finite()
            && u1.is_finite()
            && (u0 - l0).abs() <= BOUND_TOL
            && (u1 - l1).abs() <= BOUND_TOL
        {
            let (v0, v1) = (f64::midpoint(l0, u0), f64::midpoint(l1, u1));
            let slope = v1 - v0;
            if slope.abs() > BOUND_TOL && v0.abs() <= 1e6 && slope.abs() <= 1e6 {
                work.probed_subs.push((col, j, v0, slope));
            }
        }
    }
    common_updates
}

fn restore_undo(undo: &[(usize, f64, f64)], lb: &mut [f64], ub: &mut [f64]) {
    for &(col, ol, ou) in undo.iter().rev() {
        lb[col] = ol;
        ub[col] = ou;
    }
}

fn extract_probing_implications(
    st: &mut PresolveState<'_>,
    work: &mut ProbeWork,
    j: usize,
    b0_bounds: &[(usize, f64, f64)],
) {
    let mut new_edges = Vec::new();
    let mut record = |v_j: bool, col: usize, l_c: f64, u_c: f64| {
        if col == j || st.var_types[col] != VarType::Binary {
            return;
        }
        let imp = if u_c < 0.5 && l_c < 0.5 {
            false
        } else if l_c > 0.5 && u_c > 0.5 {
            true
        } else {
            return;
        };
        new_edges.push((j, v_j, col, imp));
        if st.orig_conflicts.len() >= MAX_PROBING_CONFLICTS {
            return;
        }
        let forbidden_c = !imp;
        if let Some(dbg) = st.debug_sol.as_ref() {
            let (cj, cc, rhs, label) = match (v_j, forbidden_c) {
                (false, true) => (-1.0, 1.0, 0.0, "presolve_probe_impl_00"),
                (false, false) => (-1.0, -1.0, -1.0, "presolve_probe_impl_01"),
                (true, true) => (1.0, 1.0, 1.0, "presolve_probe_impl_10"),
                (true, false) => (1.0, -1.0, 0.0, "presolve_probe_impl_11"),
            };
            dbg.check_le_cut(
                &[ColIdx(j as u32), ColIdx(col as u32)],
                &[cj, cc],
                rhs,
                label,
            );
        }
        st.orig_conflicts.push((j, v_j, col, forbidden_c));
    };
    for &(col, l0, u0) in b0_bounds {
        record(false, col, l0, u0);
    }
    for &(col, _, _) in &work.undo[1] {
        record(true, col, st.lb[col], st.ub[col]);
    }
    for (c0, v0, c1, v1) in new_edges {
        work.add_implication(c0, v0, c1, v1);
    }
}

fn drain_impl_queue(
    st: &mut PresolveState<'_>,
    work: &mut ProbeWork,
    stamp: u32,
    row_stamp: u32,
    branch: usize,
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
            if st.lb[tc] > tv + BOUND_TOL || st.ub[tc] < tv - BOUND_TOL {
                return false;
            }
            let dirs = (tv > st.lb[tc] + BOUND_TOL, tv < st.ub[tc] - BOUND_TOL);
            if dirs.0 || dirs.1 {
                work.record_undo(branch, stamp, tc, st.lb[tc], st.ub[tc]);
                st.lb[tc] = tv;
                st.ub[tc] = tv;
                work.lit_queue.push_back(to_lit);
                work.enqueue_directional(tc, dirs, usize::MAX, Some(row_stamp));
            }
        }
    }
    true
}

fn probe_fbbt_step(
    st: &mut PresolveState<'_>,
    work: &mut ProbeWork,
    seed_col: usize,
    stamp: u32,
    branch: usize,
) -> (bool, u32) {
    let row_stamp = work.row_marks.next();
    let max_pops = MAX_PROBE_ROW_POPS
        .saturating_sub(work.totals.pops)
        .min(MAX_BRANCH_POPS);
    let max_nz = MAX_PROBE_NONZEROS
        .saturating_sub(work.totals.nz)
        .min(MAX_BRANCH_NZ);
    work.queue.clear();
    work.lit_queue.clear();
    work.enqueue_directional(seed_col, (branch == 1, branch == 0), usize::MAX, None);
    work.lit_queue.push_back(bin_lit(seed_col, branch == 1));

    let (mut feasible, mut pops, mut nz_scanned) = (true, 0usize, 0usize);
    loop {
        if !drain_impl_queue(st, work, stamp, row_stamp, branch, &mut nz_scanned) {
            feasible = false;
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
        let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        if (act.inf_min == 0 && act.fin_min > st.row_rhs[i] + FEAS_TOL)
            || (act.inf_max == 0 && act.fin_max < st.row_lhs[i] - FEAS_TOL)
        {
            feasible = false;
            break;
        }
        if act.inf_min > 1 && act.inf_max > 1 {
            continue;
        }
        let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
        for idx in 0..st.row_cols[i].len() {
            let (j, a) = (st.row_cols[i][idx], st.row_vals[i][idx]);
            if a.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(st.var_types[j], act, lhs, rhs, a, st.lb[j], st.ub[j])
            {
                if eff_l > eff_u + BOUND_TOL {
                    feasible = false;
                    break;
                }
                let dirs = (eff_l > st.lb[j] + BOUND_TOL, eff_u < st.ub[j] - BOUND_TOL);
                work.record_undo(branch, stamp, j, st.lb[j], st.ub[j]);
                st.lb[j] = eff_l;
                st.ub[j] = eff_u;
                if st.var_types[j] == VarType::Binary && (eff_u - eff_l).abs() <= BOUND_TOL {
                    work.lit_queue.push_back(bin_lit(j, eff_l > 0.5));
                }
                work.enqueue_directional(j, dirs, i, Some(row_stamp));
            }
        }
        if feasible && !work.one_of.groups.is_empty() {
            let mut one_of = std::mem::take(&mut work.one_of);
            feasible = one_of.propagate_row(st, i, act, &mut |s, q| {
                work.record_undo(branch, stamp, q, s.lb[q], s.ub[q]);
                s.lb[q] = 0.0;
                s.ub[q] = 0.0;
                work.lit_queue.push_back(bin_lit(q, false));
                work.enqueue_directional(q, (false, true), i, Some(row_stamp));
                true
            });
            work.one_of = one_of;
        }
        if !feasible {
            break;
        }
    }

    while let Some(r) = work.queue.pop_front() {
        work.in_queue[r] = false;
    }
    work.lit_queue.clear();
    work.totals.pops += pops;
    work.totals.nz += nz_scanned;
    crate::work::add((pops + nz_scanned) as u64);
    (feasible, row_stamp)
}

fn apply_probed_substitutions(
    st: &mut PresolveState<'_>,
    subs: &[(usize, usize, f64, f64)],
    budget: Budget,
) -> bool {
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };
    let mut changed = false;
    for &(elim, target, offset, slope) in subs {
        if budget.is_time_exceeded() {
            break;
        }
        if elim == target
            || st.substituted[elim]
            || st.substituted[target]
            || st.is_fixed(elim)
            || st.is_fixed(target)
        {
            continue;
        }
        st.commit_linear_sub(
            usize::MAX,
            elim,
            offset,
            vec![(target, slope)],
            &mut col_rows,
            Some(("presolve_probe_sub_le", "presolve_probe_sub_ge")),
        );
        changed = true;
    }
    changed
}

fn collect_probe_lifts(
    st: &PresolveState<'_>,
    inc_rows: &[(u32, bool)],
    touched: (&[u32], u32),
    var_branch: (usize, bool),
    out: &mut Vec<ProbeLift>,
) {
    let ((row_touched_mark, row_stamp), (j, branch_one)) = (touched, var_branch);
    let mut checked = 0usize;
    for &(r_u32, _) in inc_rows {
        let r = r_u32 as usize;
        if !st.active_rows[r] || row_touched_mark[r] != row_stamp {
            continue;
        }
        checked += 1;
        if checked > 256 {
            break;
        }
        let (lhs, rhs) = (st.row_lhs[r], st.row_rhs[r]);
        let is_le = !lhs.is_finite() && rhs.is_finite();
        let is_ge = lhs.is_finite() && !rhs.is_finite();
        if !is_le && !is_ge {
            continue;
        }
        let mut pos_iter = st.row_cols[r].iter().enumerate().filter(|&(_, &c)| c == j);
        let (Some((pos, _)), None) = (pos_iter.next(), pos_iter.next()) else {
            continue;
        };
        if st.row_vals[r][pos].abs() <= 1e-12 {
            continue;
        }
        let act = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
        let (side, act_inf, act_val) = if is_le {
            (rhs, act.inf_max, act.fin_max)
        } else {
            (lhs, act.inf_min, act.fin_min)
        };
        if act_inf != 0 {
            continue;
        }
        let slack = if is_le {
            side - act_val
        } else {
            act_val - side
        };
        if !slack.is_finite()
            || slack <= 1e-6 * (1.0 + side.abs())
            || slack > 1e9 * (1.0 + st.row_vals[r][pos].abs())
        {
            continue;
        }
        let (mut scale_mag, mut min_nz) = (side.abs().max(slack.abs()).max(act_val.abs()), 1.0_f64);
        for &v in &st.row_vals[r] {
            let av = v.abs();
            if av > 0.0 {
                scale_mag = scale_mag.max(av);
                min_nz = min_nz.min(av);
            }
        }
        let err = (st.row_vals[r].len() as f64 + 8.0) * f64::EPSILON * scale_mag;
        if err.is_finite() && err <= 1e-9 * min_nz {
            out.push(ProbeLift {
                row: r,
                pos,
                is_le,
                branch_one,
                slack,
            });
        }
    }
}

fn apply_probe_lifts(st: &mut PresolveState<'_>, lifts: &[ProbeLift]) -> bool {
    let mut touched_rows = Vec::new();
    for &l in lifts {
        if !st.active_rows[l.row] {
            continue;
        }
        let sign = if l.is_le == l.branch_one { 1.0 } else { -1.0 };
        st.row_vals[l.row][l.pos] += sign * l.slack;
        if !l.branch_one {
            if l.is_le {
                st.row_rhs[l.row] -= l.slack;
            } else {
                st.row_lhs[l.row] += l.slack;
            }
        }
        st.check_row_paranoia(l.row, "presolve_probe_lift_le", "presolve_probe_lift_ge");
        st.stats.coeffs_tightened += 1;
        touched_rows.push(l.row);
    }
    touched_rows.sort_unstable();
    touched_rows.dedup();
    for &r in &touched_rows {
        st.prune_row_zeros(r);
    }
    !touched_rows.is_empty()
}

#[cfg(test)]
mod tests {
    use super::{ProbeLift, apply_probe_lifts};
    use crate::index::ColIdx;
    use crate::presolve::state::PresolveState;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::heuristics::verify_original_solution;
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    #[test]
    fn probe_lift_lost_term_finds_true_optimum() {
        let costs = [3.0, 2.0, 11.0, 10.0, 4.0, 9.0, 9.0, 6.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(i, &obj)| Variable {
                name: format!("v{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let row = |name: &str, sense: RowSense, cols: &[u32]| {
            let (lhs, rhs) = match sense {
                RowSense::Eq => (1.0, 1.0),
                RowSense::Le => (f64::NEG_INFINITY, 1.0),
                RowSense::Ge => (1.0, f64::INFINITY),
                RowSense::Free => (f64::NEG_INFINITY, f64::INFINITY),
            };
            ConstraintRow {
                name: name.into(),
                sense,
                lhs,
                rhs,
                cols: cols.iter().map(|&c| ColIdx(c)).collect(),
                vals: vec![1.0; cols.len()],
            }
        };
        let prob = MipProblem::new(
            "probe_lift_lost_term".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![
                row("r0", RowSense::Eq, &[3, 4, 7]),
                row("r1", RowSense::Eq, &[1, 2, 6]),
                row("r2", RowSense::Le, &[6, 7]),
                row("r3", RowSense::Le, &[0, 3, 4, 5]),
                row("r4", RowSense::Eq, &[1, 3, 4, 5]),
                row("r5", RowSense::Ge, &[0, 1, 3, 6]),
                row("r6", RowSense::Eq, &[0, 4, 5, 6]),
            ],
        );
        let res = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(res.stats.status, SolveStatus::Optimal);
        assert!(
            res.stats
                .primal_bound
                .is_some_and(|obj| (obj - 11.0).abs() <= 1e-6)
        );
        assert!(
            res.solution
                .as_ref()
                .is_some_and(|s| verify_original_solution(&prob, &s.values).is_some())
        );
    }

    #[test]
    fn apply_probe_lifts_prunes_zero_entries() {
        let vars = (0..2)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.0,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![1.0, 1.0],
        }];
        let prob = MipProblem::new("p".into(), "o".into(), ObjSense::Minimize, 0.0, vars, rows);
        let Ok(mut st) = PresolveState::init(&prob, None) else {
            return;
        };
        let lifts = [
            ProbeLift {
                row: 0,
                pos: 0,
                is_le: true,
                branch_one: false,
                slack: 1.0,
            },
            ProbeLift {
                row: 0,
                pos: 1,
                is_le: true,
                branch_one: true,
                slack: 0.5,
            },
        ];
        assert!(apply_probe_lifts(&mut st, &lifts));
        assert!(st.row_vals[0].iter().all(|v| v.abs() > 1e-13));
        assert_eq!(st.row_cols[0], vec![1]);
        assert!((st.row_vals[0][0] - 1.5).abs() <= 1e-12);
    }
}
