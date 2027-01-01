//! Budgeted deterministic root binary probing with one-of clique propagation,
//! probe lifting, and zero-fill-in affine substitutions.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::probe_engine::{
    ProbeEngine, ProbeMode, apply_var_bound, check_var_paranoia, restore_undo,
};
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity};
use crate::presolve::{BOUND_TOL, MAX_PROBE_ROW_POPS, MAX_PROBE_VARS, MAX_PROBING_CONFLICTS};
use crate::problem::VarType;

const MAX_PROBE_NONZEROS: usize = 4_000_000;
const MAX_CONSECUTIVE_MISSES: usize = 512;
const MAX_BRANCH_POPS: usize = 800;
const MAX_BRANCH_NZ: usize = 60_000;

const IMPL_CUTS: [[(f64, f64, f64, &str); 2]; 2] = [
    [
        (-1.0, -1.0, -1.0, "presolve_probe_impl_01"),
        (-1.0, 1.0, 0.0, "presolve_probe_impl_00"),
    ],
    [
        (1.0, -1.0, 0.0, "presolve_probe_impl_11"),
        (1.0, 1.0, 1.0, "presolve_probe_impl_10"),
    ],
];

#[derive(Debug, Clone, Copy)]
struct ProbeLift {
    row: usize,
    pos: usize,
    is_le: bool,
    branch_one: bool,
    slack: f64,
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
    let Some(mut engine) = ProbeEngine::build(st, budget, ProbeMode::Standard) else {
        return PassResult::Unchanged;
    };
    let mut cands: Vec<(usize, usize)> = (0..n)
        .filter(|&j| {
            !st.substituted[j]
                && st.var_types[j] == VarType::Binary
                && (st.ub[j] - st.lb[j]) > 0.5
                && !engine.col_rows[j].is_empty()
        })
        .map(|j| (j, engine.col_rows[j].len()))
        .collect();
    if cands.is_empty() {
        return PassResult::Unchanged;
    }
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let (len, start) = (cands.len(), *cursor % cands.len());
    let (mut changed, mut misses) = (false, 0usize);
    let (mut undo, mut probed_subs) = ([Vec::new(), Vec::new()], Vec::new());
    for step in 0..len.min(MAX_PROBE_VARS) {
        if engine.totals.pops >= MAX_PROBE_ROW_POPS
            || engine.totals.nz >= MAX_PROBE_NONZEROS
            || misses >= MAX_CONSECUTIVE_MISSES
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
        match probe_single_binary(st, &mut engine, &mut undo, &mut probed_subs, j) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => {
                changed = true;
                misses = 0;
            }
            PassResult::Unchanged => misses += 1,
        }
    }

    changed |= !probed_subs.is_empty()
        && !budget.is_time_exceeded()
        && apply_probed_substitutions(st, &probed_subs, budget);
    PassResult::from_bool(changed)
}

#[inline]
fn branch_limits(engine: &ProbeEngine) -> (usize, usize, bool) {
    (
        MAX_PROBE_ROW_POPS
            .saturating_sub(engine.totals.pops)
            .min(MAX_BRANCH_POPS),
        MAX_PROBE_NONZEROS
            .saturating_sub(engine.totals.nz)
            .min(MAX_BRANCH_NZ),
        true,
    )
}

fn probe_single_binary(
    st: &mut PresolveState<'_>,
    engine: &mut ProbeEngine,
    undo: &mut [Vec<(usize, f64, f64)>; 2],
    probed_subs: &mut Vec<(usize, usize, f64, f64)>,
    j: usize,
) -> PassResult {
    let lim0 = branch_limits(engine);
    let (feas0, _, row_stamp0) = engine.propagate_seeds(st, &[(j, false)], &mut undo[0], lim0);
    let mut b0_bounds = Vec::with_capacity(undo[0].len());
    let mut lifts = Vec::new();
    if feas0 {
        b0_bounds.extend(
            undo[0]
                .iter()
                .map(|&(col, _, _)| (col, st.lb[col], st.ub[col])),
        );
        if undo[0].len() > 1 {
            collect_probe_lifts(
                st,
                &engine.col_rows[j],
                (&engine.row_marks.marks, row_stamp0),
                (j, false),
                &mut lifts,
            );
        }
    }
    restore_undo(&undo[0], &mut st.lb, &mut st.ub);

    let lim1 = branch_limits(engine);
    let (feas1, stamp1, row_stamp1) = engine.propagate_seeds(st, &[(j, true)], &mut undo[1], lim1);
    match (feas0, feas1) {
        (false, false) => {
            restore_undo(&undo[1], &mut st.lb, &mut st.ub);
            return PassResult::Infeasible;
        }
        (false, true) => {
            for &(col, _, _) in &undo[1] {
                check_var_paranoia(st, col, st.lb[col], st.ub[col], "presolve_probe_fix1");
            }
            st.stats.probing_fixings += 1;
            st.stats.bounds_tightened += undo[1].len();
            return PassResult::Changed;
        }
        (true, false) => {
            restore_undo(&undo[1], &mut st.lb, &mut st.ub);
            for &(col, nl, nu) in &b0_bounds {
                apply_var_bound(st, col, nl, nu, "presolve_probe_fix0");
            }
            st.stats.probing_fixings += 1;
            return PassResult::Changed;
        }
        (true, true) => {}
    }

    if undo[1].len() > 1 {
        collect_probe_lifts(
            st,
            &engine.col_rows[j],
            (&engine.row_marks.marks, row_stamp1),
            (j, true),
            &mut lifts,
        );
    }
    extract_probing_implications(st, engine, j, &b0_bounds, &undo[1]);
    let common = collect_common_and_probed_subs(
        st,
        &engine.col_marks.marks,
        stamp1,
        j,
        &b0_bounds,
        probed_subs,
    );
    restore_undo(&undo[1], &mut st.lb, &mut st.ub);

    let mut changed = false;
    if !apply_common_probe_bounds(st, &common).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    PassResult::from_bool(changed | apply_probe_lifts(st, &lifts))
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
        if !imp_l && !imp_u {
            continue;
        }
        let eff_l = if imp_l { cl } else { st.lb[col] };
        let eff_u = if imp_u { cu } else { st.ub[col] };
        if eff_l > eff_u + BOUND_TOL {
            return PassResult::Infeasible;
        }
        apply_var_bound(st, col, eff_l, eff_u, "presolve_probe_common");
        changed = true;
    }
    PassResult::from_bool(changed)
}

fn collect_common_and_probed_subs(
    st: &PresolveState<'_>,
    col_marks: &[u32],
    stamp1: u32,
    j: usize,
    b0_bounds: &[(usize, f64, f64)],
    probed_subs: &mut Vec<(usize, usize, f64, f64)>,
) -> Vec<(usize, f64, f64)> {
    let mut common = Vec::new();
    for &(col, l0, u0) in b0_bounds {
        if col == j || col_marks[col] != stamp1 {
            continue;
        }
        let (l1, u1) = (st.lb[col], st.ub[col]);
        common.push((col, l0.min(l1), u0.max(u1)));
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
                probed_subs.push((col, j, v0, slope));
            }
        }
    }
    common
}

fn extract_probing_implications(
    st: &mut PresolveState<'_>,
    engine: &mut ProbeEngine,
    j: usize,
    b0_bounds: &[(usize, f64, f64)],
    undo1: &[(usize, f64, f64)],
) {
    let mut new_edges = Vec::new();
    let mut record = |v_j: bool, col: usize, l_c: f64, u_c: f64| {
        if col == j || st.var_types[col] != VarType::Binary {
            return;
        }
        let Some(imp) = (u_c < 0.5 && l_c < 0.5)
            .then_some(false)
            .or_else(|| (l_c > 0.5 && u_c > 0.5).then_some(true))
        else {
            return;
        };
        new_edges.push((j, v_j, col, imp));
        if st.orig_conflicts.len() >= MAX_PROBING_CONFLICTS {
            return;
        }
        let forbidden_c = !imp;
        if let Some(dbg) = st.debug_sol.as_ref() {
            let (cj, cc, rhs, label) = IMPL_CUTS[usize::from(v_j)][usize::from(forbidden_c)];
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
    for (c0, v0, c1, v1) in new_edges {
        engine.add_lit_implication(
            crate::conflict_graph::BinLit::from_val(c0, v0),
            crate::conflict_graph::BinLit::from_val(c1, v1),
        );
    }
}

fn apply_probed_substitutions(
    st: &mut PresolveState<'_>,
    subs: &[(usize, usize, f64, f64)],
    budget: Budget,
) -> bool {
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, budget) else {
        return false;
    };
    let mut changed = false;
    for &(elim, target, offset, slope) in subs {
        if budget.is_time_exceeded() {
            break;
        }
        if elim != target
            && !st.substituted[elim]
            && !st.substituted[target]
            && !st.is_fixed(elim)
            && !st.is_fixed(target)
        {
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
    for &(r_u32, _) in inc_rows
        .iter()
        .filter(|&&(r, _)| st.active_rows[r as usize] && row_touched_mark[r as usize] == row_stamp)
        .take(256)
    {
        let r = r_u32 as usize;
        let (lhs, rhs) = (st.row_lhs[r], st.row_rhs[r]);
        if lhs.is_finite() == rhs.is_finite() {
            continue;
        }
        let is_le = rhs.is_finite();
        let mut pos_iter = st.row_cols[r].iter().enumerate().filter(|&(_, &c)| c == j);
        let (Some((pos, _)), None) = (pos_iter.next(), pos_iter.next()) else {
            continue;
        };
        if st.row_vals[r][pos].abs() <= 1e-12 {
            continue;
        }
        let act = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
        let (side, act_inf, act_val, sign) = if is_le {
            (rhs, act.inf_max, act.fin_max, 1.0)
        } else {
            (lhs, act.inf_min, act.fin_min, -1.0)
        };
        let slack = sign * (side - act_val);
        if act_inf != 0
            || !slack.is_finite()
            || slack <= 1e-6 * (1.0 + side.abs())
            || slack > 1e9 * (1.0 + st.row_vals[r][pos].abs())
        {
            continue;
        }
        let (scale_mag, min_nz) = st.row_vals[r]
            .iter()
            .map(|v| v.abs())
            .filter(|&a| a > 0.0)
            .fold(
                (side.abs().max(slack.abs()).max(act_val.abs()), 1.0_f64),
                |(sm, mn), a| (sm.max(a), mn.min(a)),
            );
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
        let col = st.row_cols[l.row][l.pos];
        let old_v = st.row_vals[l.row][l.pos];
        let new_v = old_v + sign * l.slack;
        st.row_vals[l.row][l.pos] = if st.is_safe_merged_zero(col, new_v, old_v.abs().max(l.slack))
        {
            0.0
        } else {
            new_v
        };
        if !l.branch_one {
            let bound = if l.is_le {
                &mut st.row_rhs[l.row]
            } else {
                &mut st.row_lhs[l.row]
            };
            *bound += if l.is_le { -l.slack } else { l.slack };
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
