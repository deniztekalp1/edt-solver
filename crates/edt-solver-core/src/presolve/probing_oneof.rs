//! One-of (`sum x_i == 1`) clique propagation and lifting/substitution helpers for binary probing.

use crate::budget::Budget;
use crate::presolve::state::{PresolveState, RowActivity, compute_row_activity};
use crate::presolve::{BOUND_TOL, FEAS_TOL, LinearSub, PostsolveOp};
use crate::problem::VarType;

const MAX_ONEOF_ROW_LEN: usize = 256;
const MAX_GROUPS_PER_COL: usize = 4;

#[derive(Debug, Clone, Copy)]
pub(super) struct ProbeLift {
    pub(super) row: usize,
    pub(super) pos: usize,
    pub(super) is_le: bool,
    pub(super) branch_one: bool,
    pub(super) slack: f64,
}

/// Index of binary set-partitioning (`sum_{i in G} x_i == 1`) groups used for exact
/// clique-complement propagation during binary probing.
#[derive(Default)]
pub(super) struct OneOfIndex {
    groups: Vec<Vec<usize>>,
    col_groups: Vec<Vec<u32>>,
    member_mark: Vec<u32>,
    mark_stamp: u32,
    cand_buf: Vec<usize>,
}

impl OneOfIndex {
    pub(super) fn build(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let n = st.num_vars();
        let m = st.active_rows.len();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut col_groups: Vec<Vec<u32>> = vec![Vec::new(); n];

        for i in 0..m {
            if i.is_multiple_of(8_192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.is_eq_row(i, 1e-12)
                || st.row_cols[i].len() < 2
                || st.row_cols[i].len() > MAX_ONEOF_ROW_LEN
            {
                continue;
            }
            let mut rhs_eff = st.row_rhs[i];
            let mut members = Vec::new();
            let mut sign = 0.0_f64;
            let mut ok = true;
            for (&c, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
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
                if st.var_types[c] != VarType::Binary
                    || st.lb[c].abs() > BOUND_TOL
                    || (st.ub[c] - 1.0).abs() > BOUND_TOL
                {
                    ok = false;
                    break;
                }
                let s = if (a - 1.0).abs() <= 1e-12 {
                    1.0
                } else if (a + 1.0).abs() <= 1e-12 {
                    -1.0
                } else {
                    ok = false;
                    break;
                };
                if sign == 0.0 {
                    sign = s;
                } else if (sign - s).abs() > 1e-12 {
                    ok = false;
                    break;
                }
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
            member_mark: vec![0; n],
            mark_stamp: 1,
            cand_buf: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    fn next_mark(&mut self) -> u32 {
        self.mark_stamp = self.mark_stamp.wrapping_add(1);
        if self.mark_stamp == 0 {
            self.member_mark.fill(0);
            self.mark_stamp = 1;
        }
        self.mark_stamp
    }

    /// Checks whether row `row` forces at least one binary in `S` to be `1` where `S ⊆ G` for a
    /// `sum_{q in G} x_q == 1` group; if so, calls `fix_zero(q)` for every unfixed `q in G \ S`.
    /// Returns `false` if a contradiction (`lb[q] > 0`) is detected.
    pub(super) fn propagate_row<F>(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        act: RowActivity,
        fix_zero: &mut F,
    ) -> bool
    where
        F: FnMut(&mut PresolveState<'_>, usize) -> bool,
    {
        if self.groups.is_empty() {
            return true;
        }
        let rhs = st.row_rhs[row];
        if rhs.is_finite()
            && act.inf_min == 0
            && !self.propagate_one_side(st, row, act.fin_min, rhs, true, fix_zero)
        {
            return false;
        }
        let lhs = st.row_lhs[row];
        !lhs.is_finite()
            || act.inf_max != 0
            || self.propagate_one_side(st, row, act.fin_max, lhs, false, fix_zero)
    }

    fn propagate_one_side<F>(
        &mut self,
        st: &mut PresolveState<'_>,
        row: usize,
        base_act: f64,
        bound: f64,
        is_le: bool,
        fix_zero: &mut F,
    ) -> bool
    where
        F: FnMut(&mut PresolveState<'_>, usize) -> bool,
    {
        self.cand_buf.clear();
        let mut relax_sum = 0.0_f64;
        for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
            let matches_side = if is_le { a < -1e-12 } else { a > 1e-12 };
            if !matches_side || st.var_types[c] != VarType::Binary {
                continue;
            }
            if st.ub[c] - st.lb[c] <= BOUND_TOL {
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

        let first = self.cand_buf[0];
        let mut shared_gid = None;
        for &gid in &self.col_groups[first] {
            if self.cand_buf[1..]
                .iter()
                .all(|&c| self.col_groups[c].contains(&gid))
            {
                shared_gid = Some(gid as usize);
                break;
            }
        }
        let Some(gid) = shared_gid else {
            return true;
        };
        if self.cand_buf.len() >= self.groups[gid].len() {
            return true;
        }

        let mark = self.next_mark();
        for &c in &self.cand_buf {
            self.member_mark[c] = mark;
        }
        for idx in 0..self.groups[gid].len() {
            let q = self.groups[gid][idx];
            if self.member_mark[q] == mark {
                continue;
            }
            if st.lb[q] > BOUND_TOL {
                return false;
            }
            if st.ub[q] > BOUND_TOL && !fix_zero(st, q) {
                return false;
            }
        }
        true
    }
}

/// Applies primal-exact affine substitutions `x_elim = offset + slope * x_target` discovered when
/// probing binary `x_target` fixes `x_elim` to distinct values in both branches (zero fill-in).
pub(super) fn apply_probed_substitutions(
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
pub(super) fn collect_probe_lifts(
    st: &PresolveState<'_>,
    inc_rows: &[(u32, bool)],
    touched: (&[u32], u32),
    var_branch: (usize, bool),
    out: &mut Vec<ProbeLift>,
) {
    let (row_touched_mark, row_stamp) = touched;
    let (j, branch_one) = var_branch;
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
        let mut scale_mag = if is_le { rhs.abs() } else { lhs.abs() };
        let mut min_nz = 1.0_f64;
        for &v in &st.row_vals[r] {
            let av = v.abs();
            if av > 0.0 {
                scale_mag = scale_mag.max(av);
                if av < min_nz {
                    min_nz = av;
                }
            }
        }
        let step_err_ok = |slack: f64, act_val: f64| {
            let sm = scale_mag.max(slack.abs()).max(act_val.abs());
            let err = (st.row_vals[r].len() as f64 + 8.0) * f64::EPSILON * sm;
            err.is_finite() && err <= 1e-9 * min_nz
        };
        if is_le && act.inf_max == 0 && act.fin_max < rhs - 1e-6 * (1.0 + rhs.abs()) {
            let slack = rhs - act.fin_max;
            if slack.is_finite()
                && slack <= 1e9 * (1.0 + st.row_vals[r][pos].abs())
                && step_err_ok(slack, act.fin_max)
            {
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
            if slack.is_finite()
                && slack <= 1e9 * (1.0 + st.row_vals[r][pos].abs())
                && step_err_ok(slack, act.fin_min)
            {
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

pub(super) fn apply_probe_lifts(st: &mut PresolveState<'_>, lifts: &[ProbeLift]) -> bool {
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
