//! Budgeted deterministic root binary probing using dirty-queue FBBT with an undo log.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity, implied_var_bounds};
use crate::presolve::{
    BOUND_TOL, FEAS_TOL, MAX_PROBE_ROW_POPS, MAX_PROBE_VARS, MAX_PROBING_CONFLICTS,
};
use crate::problem::VarType;
use std::collections::VecDeque;

const MAX_PROBE_ROW_LEN: usize = 256;
const MAX_PROBE_NONZEROS: usize = 4_000_000;
const MAX_CONSECUTIVE_MISSES: usize = 96;

#[derive(Debug, Clone, Copy)]
struct ProbeLift {
    row: usize,
    pos: usize,
    is_le: bool,
    branch_one: bool,
    slack: f64,
}

struct ProbeWork {
    col_rows: Vec<Vec<usize>>,
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    touched_mark: Vec<u32>,
    stamp: u32,
    undo0: Vec<(usize, f64, f64)>,
    undo1: Vec<(usize, f64, f64)>,
    total_pops: usize,
    total_nz: usize,
}

impl ProbeWork {
    fn new(st: &PresolveState<'_>) -> Self {
        let n = st.num_vars();
        let m = st.active_rows.len();
        Self {
            col_rows: st.build_col_incidence(MAX_PROBE_ROW_LEN, 1e-12),
            queue: VecDeque::new(),
            in_queue: vec![false; m],
            touched_mark: vec![0; n],
            stamp: 1,
            undo0: Vec::new(),
            undo1: Vec::new(),
            total_pops: 0,
            total_nz: 0,
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.touched_mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

/// Pass G: Tentatively fixes high-degree binary variables to `0` and `1` to extract fixings,
/// common bound tightenings, and 2-literal binary implications.
pub(super) fn run_binary_probing(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let n = st.num_vars();
    if n == 0 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }

    let mut work = ProbeWork::new(st);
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
    cands.truncate(MAX_PROBE_VARS);

    let mut changed = false;
    let mut consecutive_misses = 0usize;
    for (j, _) in cands {
        if work.total_pops >= MAX_PROBE_ROW_POPS
            || work.total_nz >= MAX_PROBE_NONZEROS
            || consecutive_misses >= MAX_CONSECUTIVE_MISSES
            || budget.is_time_exceeded()
        {
            break;
        }
        if (st.ub[j] - st.lb[j]) <= 0.5 {
            continue;
        }
        match probe_single_binary(st, &mut work, j) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => {
                changed = true;
                consecutive_misses = 0;
            }
            PassResult::Unchanged => {
                consecutive_misses += 1;
            }
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn probe_single_binary(st: &mut PresolveState<'_>, work: &mut ProbeWork, j: usize) -> PassResult {
    // Probe branch 0: fix x_j = 0.
    work.undo0.clear();
    let stamp0 = work.next_stamp();
    work.touched_mark[j] = stamp0;
    work.undo0.push((j, st.lb[j], st.ub[j]));
    st.ub[j] = 0.0;
    let feas0 = probe_fbbt_step(st, work, j, stamp0, false);

    let mut b0_bounds = Vec::with_capacity(work.undo0.len());
    let mut lifts0 = Vec::new();
    if feas0 {
        for &(col, _, _) in &work.undo0 {
            b0_bounds.push((col, st.lb[col], st.ub[col]));
        }
        if work.undo0.len() > 1 {
            collect_probe_lifts(st, &work.col_rows[j], j, false, &mut lifts0);
        }
    }
    restore_undo(&work.undo0, &mut st.lb, &mut st.ub);

    // Probe branch 1: fix x_j = 1.
    work.undo1.clear();
    let stamp1 = work.next_stamp();
    work.touched_mark[j] = stamp1;
    work.undo1.push((j, st.lb[j], st.ub[j]));
    st.lb[j] = 1.0;
    let feas1 = probe_fbbt_step(st, work, j, stamp1, true);

    if !feas0 && !feas1 {
        restore_undo(&work.undo1, &mut st.lb, &mut st.ub);
        return PassResult::Infeasible;
    }
    if !feas0 && feas1 {
        if let Some(dbg) = st.debug_sol {
            for &(col, _, _) in &work.undo1 {
                dbg.check_var_bound(
                    ColIdx(col as u32),
                    st.lb[col],
                    st.ub[col],
                    "presolve_probe_fix1",
                );
            }
        }
        st.stats.probing_fixings += 1;
        st.stats.bounds_tightened += work.undo1.len();
        return PassResult::Changed;
    }
    if feas0 && !feas1 {
        restore_undo(&work.undo1, &mut st.lb, &mut st.ub);
        for &(col, nl, nu) in &b0_bounds {
            if let Some(dbg) = st.debug_sol {
                dbg.check_var_bound(ColIdx(col as u32), nl, nu, "presolve_probe_fix0");
            }
            st.lb[col] = nl;
            st.ub[col] = nu;
        }
        st.stats.probing_fixings += 1;
        st.stats.bounds_tightened += b0_bounds.len();
        return PassResult::Changed;
    }

    let mut lifts1 = Vec::new();
    if work.undo1.len() > 1 {
        collect_probe_lifts(st, &work.col_rows[j], j, true, &mut lifts1);
    }
    extract_probing_implications(st, j, &b0_bounds, &work.undo1);
    let common_updates: Vec<(usize, f64, f64)> = b0_bounds
        .iter()
        .filter(|&&(col, _, _)| col != j && work.touched_mark[col] == stamp1)
        .map(|&(col, l0, u0)| (col, l0.min(st.lb[col]), u0.max(st.ub[col])))
        .collect();
    restore_undo(&work.undo1, &mut st.lb, &mut st.ub);

    let mut changed = false;
    for (col, cl, cu) in common_updates {
        let imp_l = cl.is_finite()
            && (!st.lb[col].is_finite() || cl > st.lb[col] + 1e-7 * (1.0 + st.lb[col].abs()));
        let imp_u = cu.is_finite()
            && (!st.ub[col].is_finite() || cu < st.ub[col] - 1e-7 * (1.0 + st.ub[col].abs()));
        if imp_l || imp_u {
            let eff_l = if imp_l { cl } else { st.lb[col] };
            let eff_u = if imp_u { cu } else { st.ub[col] };
            if eff_l > eff_u + BOUND_TOL {
                return PassResult::Infeasible;
            }
            if let Some(dbg) = st.debug_sol {
                dbg.check_var_bound(ColIdx(col as u32), eff_l, eff_u, "presolve_probe_common");
            }
            st.lb[col] = eff_l;
            st.ub[col] = eff_u;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    if apply_probe_lifts(st, &lifts0) {
        changed = true;
    }
    if apply_probe_lifts(st, &lifts1) {
        changed = true;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn restore_undo(undo: &[(usize, f64, f64)], lb: &mut [f64], ub: &mut [f64]) {
    for &(col, ol, ou) in undo.iter().rev() {
        lb[col] = ol;
        ub[col] = ou;
    }
}

/// Collects valid coefficient lifts on one-sided rows incident to probed binary `j`.
fn collect_probe_lifts(
    st: &PresolveState<'_>,
    inc_rows: &[usize],
    j: usize,
    branch_one: bool,
    out: &mut Vec<ProbeLift>,
) {
    for &r in inc_rows.iter().take(64) {
        if !st.active_rows[r] {
            continue;
        }
        let lhs = st.row_lhs[r];
        let rhs = st.row_rhs[r];
        let is_le = !lhs.is_finite() && rhs.is_finite();
        let is_ge = lhs.is_finite() && !rhs.is_finite();
        if !is_le && !is_ge {
            continue;
        }
        let mut pos_opt = None;
        let mut dup = false;
        for (idx, &c) in st.row_cols[r].iter().enumerate() {
            if c == j {
                if pos_opt.is_some() {
                    dup = true;
                    break;
                }
                pos_opt = Some(idx);
            }
        }
        let Some(pos) = pos_opt else {
            continue;
        };
        if dup || st.row_vals[r][pos].abs() <= 1e-12 {
            continue;
        }
        let act = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
        if is_le && act.inf_max == 0 && act.fin_max < rhs - 1e-6 * (1.0 + rhs.abs()) {
            let slack = rhs - act.fin_max;
            if slack.is_finite() && slack <= 1e9 * (1.0 + st.row_vals[r][pos].abs()) {
                out.push(ProbeLift {
                    row: r,
                    pos,
                    is_le: true,
                    branch_one,
                    slack,
                });
            }
        } else if is_ge && act.inf_min == 0 && act.fin_min > lhs + 1e-6 * (1.0 + lhs.abs()) {
            let slack = act.fin_min - lhs;
            if slack.is_finite() && slack <= 1e9 * (1.0 + st.row_vals[r][pos].abs()) {
                out.push(ProbeLift {
                    row: r,
                    pos,
                    is_le: false,
                    branch_one,
                    slack,
                });
            }
        }
    }
}

fn apply_probe_lifts(st: &mut PresolveState<'_>, lifts: &[ProbeLift]) -> bool {
    let mut changed = false;
    for &l in lifts {
        if !st.active_rows[l.row] {
            continue;
        }
        if l.is_le {
            if l.branch_one {
                st.row_vals[l.row][l.pos] += l.slack;
            } else {
                st.row_vals[l.row][l.pos] -= l.slack;
                st.row_rhs[l.row] -= l.slack;
            }
        } else if l.branch_one {
            st.row_vals[l.row][l.pos] -= l.slack;
        } else {
            st.row_vals[l.row][l.pos] += l.slack;
            st.row_lhs[l.row] += l.slack;
        }
        st.check_row_paranoia(l.row, "presolve_probe_lift_le", "presolve_probe_lift_ge");
        st.stats.coeffs_tightened += 1;
        changed = true;
    }
    changed
}

fn extract_probing_implications(
    st: &mut PresolveState<'_>,
    j: usize,
    b0_bounds: &[(usize, f64, f64)],
    undo1: &[(usize, f64, f64)],
) {
    if st.orig_conflicts.len() >= MAX_PROBING_CONFLICTS {
        return;
    }
    let mut record = |v_j: bool, col: usize, l_c: f64, u_c: f64| {
        if col == j
            || st.var_types[col] != VarType::Binary
            || st.orig_conflicts.len() >= MAX_PROBING_CONFLICTS
        {
            return;
        }
        let implied_val = if u_c < 0.5 && l_c < 0.5 {
            Some(false)
        } else if l_c > 0.5 && u_c > 0.5 {
            Some(true)
        } else {
            None
        };
        let Some(imp) = implied_val else {
            return;
        };
        let forbidden_c = !imp;
        if let Some(dbg) = st.debug_sol {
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
    for &(col, _, _) in undo1 {
        record(true, col, st.lb[col], st.ub[col]);
    }
}

fn probe_fbbt_step(
    st: &mut PresolveState<'_>,
    work: &mut ProbeWork,
    seed_col: usize,
    stamp: u32,
    use_undo1: bool,
) -> bool {
    let max_pops = MAX_PROBE_ROW_POPS.saturating_sub(work.total_pops).min(400);
    let max_nz = MAX_PROBE_NONZEROS.saturating_sub(work.total_nz).min(60_000);
    work.queue.clear();
    for &r in &work.col_rows[seed_col] {
        if !work.in_queue[r] {
            work.in_queue[r] = true;
            work.queue.push_back(r);
        }
    }

    let undo = if use_undo1 {
        &mut work.undo1
    } else {
        &mut work.undo0
    };
    let mut feasible = true;
    let mut pops = 0usize;
    let mut nz_scanned = 0usize;

    while let Some(i) = work.queue.pop_front() {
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

        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            let a = st.row_vals[i][idx];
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
                if work.touched_mark[j] != stamp {
                    work.touched_mark[j] = stamp;
                    undo.push((j, st.lb[j], st.ub[j]));
                }
                st.lb[j] = eff_l;
                st.ub[j] = eff_u;
                for &r2 in &work.col_rows[j] {
                    if r2 != i && !work.in_queue[r2] {
                        work.in_queue[r2] = true;
                        work.queue.push_back(r2);
                    }
                }
            }
        }
        if !feasible {
            break;
        }
    }

    while let Some(r) = work.queue.pop_front() {
        work.in_queue[r] = false;
    }
    work.total_pops += pops;
    work.total_nz += nz_scanned;
    feasible
}
