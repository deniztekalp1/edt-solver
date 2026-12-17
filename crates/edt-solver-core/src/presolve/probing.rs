//! Budgeted deterministic root binary probing using dirty-queue FBBT with an undo log.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity, implied_var_bounds};
use crate::presolve::{
    BOUND_TOL, FEAS_TOL, LinearSub, MAX_PROBE_ROW_POPS, MAX_PROBE_VARS, MAX_PROBING_CONFLICTS,
    PostsolveOp,
};
use crate::problem::VarType;
use std::collections::VecDeque;

const MAX_PROBE_ROW_LEN: usize = 256;
const MAX_PROBE_NONZEROS: usize = 4_000_000;
const MAX_CONSECUTIVE_MISSES: usize = 512;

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
    row_touched_mark: Vec<u32>,
    row_stamp: u32,
    undo0: Vec<(usize, f64, f64)>,
    undo1: Vec<(usize, f64, f64)>,
    probed_subs: Vec<(usize, usize, f64, f64)>,
    total_pops: usize,
    total_nz: usize,
}

impl ProbeWork {
    fn new(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let n = st.num_vars();
        let m = st.active_rows.len();
        let col_rows = st.build_col_incidence_budgeted(MAX_PROBE_ROW_LEN, 1e-12, budget)?;
        Some(Self {
            col_rows,
            queue: VecDeque::new(),
            in_queue: vec![false; m],
            touched_mark: vec![0; n],
            stamp: 1,
            row_touched_mark: vec![0; m],
            row_stamp: 1,
            undo0: Vec::new(),
            undo1: Vec::new(),
            probed_subs: Vec::new(),
            total_pops: 0,
            total_nz: 0,
        })
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.touched_mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    fn next_row_stamp(&mut self) -> u32 {
        self.row_stamp = self.row_stamp.wrapping_add(1);
        if self.row_stamp == 0 {
            self.row_touched_mark.fill(0);
            self.row_stamp = 1;
        }
        self.row_stamp
    }
}

/// Pass G: Tentatively fixes high-degree binary variables to `0` and `1` to extract fixings,
/// common bound tightenings, and 2-literal binary implications.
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

    let len = cands.len();
    let start = *cursor % len;
    let max_try = len.min(MAX_PROBE_VARS);
    let mut changed = false;
    let mut consecutive_misses = 0usize;
    for step in 0..max_try {
        if work.total_pops >= MAX_PROBE_ROW_POPS
            || work.total_nz >= MAX_PROBE_NONZEROS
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
            PassResult::Unchanged => {
                consecutive_misses += 1;
            }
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
    // Probe branch 0: fix x_j = 0.
    work.undo0.clear();
    let stamp0 = work.next_stamp();
    work.touched_mark[j] = stamp0;
    work.undo0.push((j, st.lb[j], st.ub[j]));
    st.ub[j] = 0.0;
    let (feas0, row_stamp0) = probe_fbbt_step(st, work, j, stamp0, false);

    let mut b0_bounds = Vec::with_capacity(work.undo0.len());
    let mut lifts = Vec::new();
    if feas0 {
        for &(col, _, _) in &work.undo0 {
            b0_bounds.push((col, st.lb[col], st.ub[col]));
        }
        if work.undo0.len() > 1 {
            collect_probe_lifts(
                st,
                &work.col_rows[j],
                (&work.row_touched_mark, row_stamp0),
                (j, false),
                &mut lifts,
            );
        }
    }
    restore_undo(&work.undo0, &mut st.lb, &mut st.ub);

    // Probe branch 1: fix x_j = 1.
    work.undo1.clear();
    let stamp1 = work.next_stamp();
    work.touched_mark[j] = stamp1;
    work.undo1.push((j, st.lb[j], st.ub[j]));
    st.lb[j] = 1.0;
    let (feas1, row_stamp1) = probe_fbbt_step(st, work, j, stamp1, true);

    if !feas0 && !feas1 {
        restore_undo(&work.undo1, &mut st.lb, &mut st.ub);
        return PassResult::Infeasible;
    }
    if !feas0 && feas1 {
        if let Some(dbg) = st.debug_sol.as_ref() {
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

    if work.undo1.len() > 1 {
        collect_probe_lifts(
            st,
            &work.col_rows[j],
            (&work.row_touched_mark, row_stamp1),
            (j, true),
            &mut lifts,
        );
    }
    extract_probing_implications(st, j, &b0_bounds, &work.undo1);
    let common_updates = collect_common_and_probed_subs(st, work, j, stamp1, &b0_bounds);
    restore_undo(&work.undo1, &mut st.lb, &mut st.ub);

    let mut changed = match apply_common_probe_bounds(st, &common_updates) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };
    if apply_probe_lifts(st, &lifts) {
        changed = true;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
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
            let eff_l = if imp_l { cl } else { st.lb[col] };
            let eff_u = if imp_u { cu } else { st.ub[col] };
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
        if col == j || work.touched_mark[col] != stamp1 {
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
            let v0 = f64::midpoint(l0, u0);
            let v1 = f64::midpoint(l1, u1);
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

/// Applies primal-exact affine substitutions `x_elim = offset + slope * x_target` discovered when
/// probing binary `x_target` fixes `x_elim` to distinct values in both branches (zero fill-in).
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
        let obj_e = st.work_obj[elim];
        if obj_e != 0.0 {
            st.obj_offset += obj_e * offset;
            st.work_obj[target] += obj_e * slope;
            st.work_obj[elim] = 0.0;
        }
        st.substituted[elim] = true;
        st.stats.vars_substituted += 1;
        let terms = vec![(target, slope)];
        st.substitute_col_in_rows(
            usize::MAX,
            elim,
            offset,
            &terms,
            &mut col_rows,
            Some(("presolve_probe_sub_le", "presolve_probe_sub_ge")),
        );
        st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
            elim_orig: elim,
            offset,
            terms,
        }));
        changed = true;
    }
    changed
}

/// Collects valid coefficient lifts on one-sided rows incident to probed binary `j`,
/// filtering strictly to rows that had another variable's bound tightened during probing.
fn collect_probe_lifts(
    st: &PresolveState<'_>,
    inc_rows: &[usize],
    touched: (&[u32], u32),
    var_branch: (usize, bool),
    out: &mut Vec<ProbeLift>,
) {
    let (row_touched_mark, row_stamp) = touched;
    let (j, branch_one) = var_branch;
    let mut checked = 0usize;
    for &r in inc_rows {
        if !st.active_rows[r] || row_touched_mark[r] != row_stamp {
            continue;
        }
        checked += 1;
        if checked > 256 {
            break;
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
    let mut touched_rows = Vec::new();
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
        touched_rows.push(l.row);
    }
    touched_rows.sort_unstable();
    touched_rows.dedup();
    for r in &touched_rows {
        st.prune_row_zeros(*r);
    }
    !touched_rows.is_empty()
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
) -> (bool, u32) {
    let row_stamp = work.next_row_stamp();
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
                    work.row_touched_mark[r2] = row_stamp;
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
    crate::work::add((pops + nz_scanned) as u64);
    (feasible, row_stamp)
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

    fn build_probe_lift_lost_term_problem() -> MipProblem {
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
        let rows = vec![
            row("r0", RowSense::Eq, &[3, 4, 7]),
            row("r1", RowSense::Eq, &[1, 2, 6]),
            row("r2", RowSense::Le, &[6, 7]),
            row("r3", RowSense::Le, &[0, 3, 4, 5]),
            row("r4", RowSense::Eq, &[1, 3, 4, 5]),
            row("r5", RowSense::Ge, &[0, 1, 3, 6]),
            row("r6", RowSense::Eq, &[0, 4, 5, 6]),
        ];
        MipProblem::new(
            "probe_lift_lost_term".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn probe_lift_lost_term_finds_true_optimum() {
        let prob = build_probe_lift_lost_term_problem();
        let res = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(res.stats.status, SolveStatus::Optimal);
        assert!(
            res.stats
                .primal_bound
                .is_some_and(|obj| (obj - 11.0).abs() <= 1e-6),
            "expected optimum 11.0, got {:?}",
            res.stats.primal_bound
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
        assert!(
            st.row_vals[0].iter().all(|v| v.abs() > 1e-13),
            "row_vals still contains zero entry: {:?}",
            st.row_vals[0]
        );
        assert_eq!(st.row_cols[0], vec![1]);
        assert!((st.row_vals[0][0] - 1.5).abs() <= 1e-12);
    }
}
