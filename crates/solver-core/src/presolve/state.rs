//! Shared mutable working state and activity helpers for MILP presolve passes.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::presolve::{
    BOUND_TOL, FEAS_TOL, INT_ROUND_TOL, MAX_FINITE_BOUND, PostsolveOp, PresolveMap, PresolveOutput,
    PresolveStats, PresolveStatus, remap_binary_conflicts,
};
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};

/// Common outcome for presolve passes that can detect global infeasibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PassResult {
    Unchanged,
    Changed,
    Infeasible,
}

/// Shared working state mutated across presolve passes.
pub(super) struct PresolveState<'a> {
    pub(super) problem: &'a MipProblem,
    pub(super) debug_sol: Option<&'a DebugSolution>,
    pub(super) stats: PresolveStats,
    pub(super) lb: Vec<f64>,
    pub(super) ub: Vec<f64>,
    pub(super) var_types: Vec<VarType>,
    pub(super) active_rows: Vec<bool>,
    pub(super) row_lhs: Vec<f64>,
    pub(super) row_rhs: Vec<f64>,
    pub(super) row_cols: Vec<Vec<usize>>,
    pub(super) row_vals: Vec<Vec<f64>>,
    pub(super) work_obj: Vec<f64>,
    pub(super) obj_offset: f64,
    pub(super) substituted: Vec<bool>,
    pub(super) postsolve_ops: Vec<PostsolveOp>,
    pub(super) orig_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) impl_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) clique_conflicts: Vec<(usize, bool, usize, bool)>,
}

impl<'a> PresolveState<'a> {
    pub(super) fn init(
        problem: &'a MipProblem,
        debug_sol: Option<&'a DebugSolution>,
    ) -> Result<Self, Box<PresolveOutput>> {
        let n = problem.num_vars();
        let stats = PresolveStats::default();
        let mut lb = vec![0.0_f64; n];
        let mut ub = vec![0.0_f64; n];

        for (j, var) in problem.vars.iter().enumerate() {
            let (l, u) = tighten_var_domain(var.var_type, var.lb, var.ub);
            if l > u + BOUND_TOL {
                return Err(Box::new(infeasible_output(problem, lb, ub, stats)));
            }
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(ColIdx(j as u32), l, u, "presolve_init_domain");
            }
            lb[j] = l;
            ub[j] = u;
        }

        let rows = &problem.rows;
        let (row_cols, row_vals) = rows
            .iter()
            .map(|r| {
                r.cols
                    .iter()
                    .zip(&r.vals)
                    .filter(|&(_, &a)| a != 0.0)
                    .map(|(&c, &a)| (c.as_usize(), a))
                    .unzip()
            })
            .unzip();

        Ok(Self {
            problem,
            debug_sol,
            stats,
            lb,
            ub,
            var_types: problem.vars.iter().map(|v| v.var_type).collect(),
            active_rows: rows.iter().map(|r| r.sense != RowSense::Free).collect(),
            row_lhs: rows.iter().map(|r| r.lhs).collect(),
            row_rhs: rows.iter().map(|r| r.rhs).collect(),
            row_cols,
            row_vals,
            work_obj: problem.vars.iter().map(|v| v.obj).collect(),
            obj_offset: problem.obj_offset,
            substituted: vec![false; n],
            postsolve_ops: Vec::new(),
            orig_conflicts: Vec::new(),
            impl_conflicts: Vec::new(),
            clique_conflicts: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn num_vars(&self) -> usize {
        self.problem.num_vars()
    }

    #[inline]
    pub(super) fn is_fixed(&self, j: usize) -> bool {
        self.lb[j].is_finite()
            && self.ub[j].is_finite()
            && (self.ub[j] - self.lb[j]).abs() <= BOUND_TOL
    }

    #[inline]
    pub(super) fn fixed_val(&self, j: usize) -> f64 {
        let v = f64::midpoint(self.lb[j], self.ub[j]);
        if matches!(self.var_types[j], VarType::Binary | VarType::Integer) {
            v.round()
        } else {
            v
        }
    }

    #[inline]
    pub(super) fn is_eq_row(&self, i: usize, tol: f64) -> bool {
        self.active_rows[i]
            && self.row_lhs[i].is_finite()
            && self.row_rhs[i].is_finite()
            && (self.row_rhs[i] - self.row_lhs[i]).abs() <= tol
    }

    pub(super) fn active_nnz(&self) -> usize {
        let mut nnz = 0usize;
        for i in 0..self.active_rows.len() {
            if !self.active_rows[i] {
                continue;
            }
            for (&j, &a) in self.row_cols[i].iter().zip(self.row_vals[i].iter()) {
                if a.abs() > 1e-13 && !self.substituted[j] && !self.is_fixed(j) {
                    nnz += 1;
                }
            }
        }
        nnz
    }

    pub(super) fn check_row_paranoia(&self, i: usize, le_label: &str, ge_label: &str) {
        if let Some(dbg) = self.debug_sol {
            let c_idxs: Vec<ColIdx> = self.row_cols[i].iter().map(|&c| ColIdx(c as u32)).collect();
            if self.row_rhs[i].is_finite() {
                dbg.check_le_cut(&c_idxs, &self.row_vals[i], self.row_rhs[i], le_label);
            }
            if self.row_lhs[i].is_finite() {
                let neg_v: Vec<f64> = self.row_vals[i].iter().map(|&v| -v).collect();
                dbg.check_le_cut(&c_idxs, &neg_v, -self.row_lhs[i], ge_label);
            }
        }
    }

    pub(super) fn build_col_incidence_budgeted(
        &self,
        max_row_len: usize,
        coeff_tol: f64,
        budget: Budget,
    ) -> Option<Vec<Vec<usize>>> {
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); self.num_vars()];
        for i in 0..self.active_rows.len() {
            if i.is_multiple_of(8192) && budget.is_time_exceeded() {
                return None;
            }
            if !self.active_rows[i] || self.row_cols[i].len() > max_row_len {
                continue;
            }
            for (&j, &a) in self.row_cols[i].iter().zip(self.row_vals[i].iter()) {
                if a.abs() > coeff_tol && !self.substituted[j] {
                    col_rows[j].push(i);
                }
            }
        }
        Some(col_rows)
    }

    pub(super) fn prune_row_zeros(&mut self, r: usize) {
        let mut w = 0usize;
        for p in 0..self.row_cols[r].len() {
            if self.row_vals[r][p].abs() > 1e-13 {
                self.row_cols[r][w] = self.row_cols[r][p];
                self.row_vals[r][w] = self.row_vals[r][p];
                w += 1;
            }
        }
        self.row_cols[r].truncate(w);
        self.row_vals[r].truncate(w);
    }

    pub(super) fn substitute_col_in_rows(
        &mut self,
        skip_row: usize,
        elim: usize,
        offset: f64,
        terms: &[(usize, f64)],
        col_rows: &mut [Vec<usize>],
        paranoia_labels: Option<(&str, &str)>,
    ) {
        let touched_rows = std::mem::take(&mut col_rows[elim]);
        for r in touched_rows {
            if r == skip_row || !self.active_rows[r] {
                continue;
            }
            let Some(pos_e) = self.row_cols[r].iter().position(|&c| c == elim) else {
                continue;
            };
            let coeff_e = self.row_vals[r][pos_e];
            self.row_cols[r].swap_remove(pos_e);
            self.row_vals[r].swap_remove(pos_e);

            if self.row_lhs[r].is_finite() {
                self.row_lhs[r] -= coeff_e * offset;
            }
            if self.row_rhs[r].is_finite() {
                self.row_rhs[r] -= coeff_e * offset;
            }

            if terms.len() >= 16 && self.row_cols[r].len() >= 128 {
                let mut sorted_terms: Vec<(usize, f64)> = terms.to_vec();
                sorted_terms.sort_unstable_by_key(|&(k, _)| k);
                let mut matched = vec![false; sorted_terms.len()];
                let mut w = 0usize;
                for p in 0..self.row_cols[r].len() {
                    let c = self.row_cols[r][p];
                    let old_v = self.row_vals[r][p];
                    let mut v = old_v;
                    if let Ok(ti) = sorted_terms.binary_search_by_key(&c, |&(k, _)| k) {
                        matched[ti] = true;
                        v += coeff_e * sorted_terms[ti].1;
                    }
                    if v.abs() > 1e-13 {
                        if old_v.abs() <= 1e-13 {
                            col_rows[c].push(r);
                        }
                        self.row_cols[r][w] = c;
                        self.row_vals[r][w] = v;
                        w += 1;
                    }
                }
                self.row_cols[r].truncate(w);
                self.row_vals[r].truncate(w);
                for (ti, &(k, w_k)) in sorted_terms.iter().enumerate() {
                    if !matched[ti] {
                        let add_k = coeff_e * w_k;
                        if add_k.abs() > 1e-13 {
                            self.row_cols[r].push(k);
                            self.row_vals[r].push(add_k);
                            col_rows[k].push(r);
                        }
                    }
                }
            } else {
                for &(k, w_k) in terms {
                    let add_k = coeff_e * w_k;
                    if add_k.abs() <= 1e-13 {
                        continue;
                    }
                    if let Some(pos_k) = self.row_cols[r].iter().position(|&c| c == k) {
                        let old_v = self.row_vals[r][pos_k];
                        let merged = old_v + add_k;
                        if merged.abs() <= 1e-13 {
                            self.row_cols[r].swap_remove(pos_k);
                            self.row_vals[r].swap_remove(pos_k);
                        } else {
                            self.row_vals[r][pos_k] = merged;
                            if old_v.abs() <= 1e-13 {
                                col_rows[k].push(r);
                            }
                        }
                    } else {
                        self.row_cols[r].push(k);
                        self.row_vals[r].push(add_k);
                        col_rows[k].push(r);
                    }
                }
            }
            if let Some((le_lbl, ge_lbl)) = paranoia_labels {
                self.check_row_paranoia(r, le_lbl, ge_lbl);
            }
        }
    }

    pub(super) fn into_infeasible(self) -> PresolveOutput {
        infeasible_output(self.problem, self.lb, self.ub, self.stats)
    }

    pub(super) fn finalize(mut self) -> PresolveOutput {
        let n = self.num_vars();
        let mut fixed_values: Vec<Option<f64>> = vec![None; n];
        let mut orig_to_reduced: Vec<Option<usize>> = vec![None; n];
        let mut reduced_to_orig: Vec<usize> = Vec::new();
        let mut reduced_vars: Vec<Variable> = Vec::new();

        for j in 0..n {
            if self.substituted[j] {
                continue;
            }
            if self.lb[j] > self.ub[j] + BOUND_TOL {
                return self.into_infeasible();
            }
            if self.is_fixed(j) {
                let mut val = f64::midpoint(self.lb[j], self.ub[j]);
                if matches!(self.var_types[j], VarType::Binary | VarType::Integer) {
                    val = val.round();
                }
                fixed_values[j] = Some(val);
                self.obj_offset += self.work_obj[j] * val;
                self.stats.vars_fixed += 1;
            } else {
                orig_to_reduced[j] = Some(reduced_vars.len());
                reduced_to_orig.push(j);
                let mut v = self.problem.vars[j].clone();
                v.var_type = self.var_types[j];
                v.lb = self.lb[j];
                v.ub = self.ub[j];
                v.obj = self.work_obj[j];
                reduced_vars.push(v);
            }
        }

        let Some(reduced_rows) = self.build_reduced_rows(&fixed_values, &orig_to_reduced) else {
            return self.into_infeasible();
        };

        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig,
            fixed_values,
            postsolve_ops: self.postsolve_ops,
        };
        let reduced = MipProblem::new(
            self.problem.name.clone(),
            self.problem.obj_name.clone(),
            self.problem.obj_sense,
            self.obj_offset,
            reduced_vars,
            reduced_rows,
        );

        if reduced.num_vars() == 0 {
            let orig_vals = map.unmap_solution(&[]);
            let feasible = self.problem.rows.iter().all(|row| {
                if row.sense == RowSense::Free {
                    return true;
                }
                let act: f64 = row
                    .cols
                    .iter()
                    .zip(row.vals.iter())
                    .map(|(&c, &a)| a * orig_vals[c.as_usize()])
                    .sum();
                act >= row.lhs - FEAS_TOL && act <= row.rhs + FEAS_TOL
            });
            if feasible {
                return PresolveOutput {
                    status: PresolveStatus::Solved,
                    reduced,
                    map,
                    stats: self.stats,
                    fixed_solution: Some(orig_vals),
                    orig_lb: self.lb,
                    orig_ub: self.ub,
                    binary_conflicts: Vec::new(),
                };
            }
            return infeasible_output(self.problem, self.lb, self.ub, self.stats);
        }

        let binary_conflicts = remap_binary_conflicts(
            [
                self.orig_conflicts.as_slice(),
                self.impl_conflicts.as_slice(),
                self.clique_conflicts.as_slice(),
            ],
            &orig_to_reduced,
            &reduced.vars,
            &map.reduced_to_orig,
            self.debug_sol,
        );
        PresolveOutput {
            status: PresolveStatus::Reduced,
            reduced,
            map,
            stats: self.stats,
            fixed_solution: None,
            orig_lb: self.lb,
            orig_ub: self.ub,
            binary_conflicts,
        }
    }

    fn build_reduced_rows(
        &mut self,
        fixed_values: &[Option<f64>],
        orig_to_reduced: &[Option<usize>],
    ) -> Option<Vec<ConstraintRow>> {
        let mut reduced_rows = Vec::new();
        for i in 0..self.active_rows.len() {
            if !self.active_rows[i] {
                continue;
            }
            let mut shift = 0.0_f64;
            let mut r_cols = Vec::new();
            let mut r_vals = Vec::new();
            for (&orig_j, &a) in self.row_cols[i].iter().zip(self.row_vals[i].iter()) {
                if a == 0.0 {
                    continue;
                }
                if let Some(fval) = fixed_values[orig_j] {
                    shift += a * fval;
                } else if let Some(red_j) = orig_to_reduced[orig_j] {
                    r_cols.push(ColIdx(red_j as u32));
                    r_vals.push(a);
                }
            }
            let new_lhs = if self.row_lhs[i].is_finite() {
                self.row_lhs[i] - shift
            } else {
                self.row_lhs[i]
            };
            let new_rhs = if self.row_rhs[i].is_finite() {
                self.row_rhs[i] - shift
            } else {
                self.row_rhs[i]
            };

            if r_cols.is_empty() {
                if 0.0 < new_lhs - FEAS_TOL || 0.0 > new_rhs + FEAS_TOL {
                    return None;
                }
                self.stats.rows_removed += 1;
                continue;
            }

            let sense = match (new_lhs.is_finite(), new_rhs.is_finite()) {
                (true, true) if (new_rhs - new_lhs).abs() <= 1e-12 => RowSense::Eq,
                (false, true) => RowSense::Le,
                (true, false) => RowSense::Ge,
                (true, true) => {
                    if i < self.problem.rows.len() {
                        self.problem.rows[i].sense
                    } else {
                        RowSense::Le
                    }
                }
                (false, false) => RowSense::Free,
            };
            if sense == RowSense::Free {
                self.stats.rows_removed += 1;
                continue;
            }

            let name = if i < self.problem.rows.len() {
                self.problem.rows[i].name.clone()
            } else {
                format!("gf2_{i}")
            };
            reduced_rows.push(ConstraintRow {
                name,
                sense,
                lhs: new_lhs,
                rhs: new_rhs,
                cols: r_cols,
                vals: r_vals,
            });
        }
        Some(reduced_rows)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RowActivity {
    pub(super) fin_min: f64,
    pub(super) fin_max: f64,
    pub(super) inf_min: u32,
    pub(super) inf_max: u32,
}

impl RowActivity {
    pub(super) fn min_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * l } else { a * u };
        if term.is_finite() {
            (self.inf_min == 0).then_some(self.fin_min - term)
        } else {
            (self.inf_min == 1).then_some(self.fin_min)
        }
    }

    pub(super) fn max_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * u } else { a * l };
        if term.is_finite() {
            (self.inf_max == 0).then_some(self.fin_max - term)
        } else {
            (self.inf_max == 1).then_some(self.fin_max)
        }
    }
}

pub(super) fn compute_row_activity(
    cols: &[usize],
    vals: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> RowActivity {
    let mut fin_min = 0.0_f64;
    let mut fin_max = 0.0_f64;
    let mut inf_min = 0u32;
    let mut inf_max = 0u32;

    for (&j, &a) in cols.iter().zip(vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let (tmin, tmax) = if a > 0.0 {
            (a * lb[j], a * ub[j])
        } else {
            (a * ub[j], a * lb[j])
        };
        if tmin.is_finite() {
            fin_min += tmin;
        } else {
            inf_min += 1;
        }
        if tmax.is_finite() {
            fin_max += tmax;
        } else {
            inf_max += 1;
        }
    }

    RowActivity {
        fin_min,
        fin_max,
        inf_min,
        inf_max,
    }
}

/// Computes implied tightened `(new_lb, new_ub)` for variable `j` from a single row coefficient `a`.
pub(super) fn implied_var_bounds(
    var_type: VarType,
    act: RowActivity,
    lhs: f64,
    rhs: f64,
    a: f64,
    cur_l: f64,
    cur_u: f64,
) -> Option<(f64, f64)> {
    let (mut nl, mut nu) = (cur_l, cur_u);
    if rhs.is_finite()
        && let Some(mwo) = act.min_without(a, cur_l, cur_u)
    {
        let b = (rhs - mwo) / a;
        if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
            if a > 0.0 {
                nu = nu.min(b);
            } else {
                nl = nl.max(b);
            }
        }
    }
    if lhs.is_finite()
        && let Some(mwo) = act.max_without(a, cur_l, cur_u)
    {
        let b = (lhs - mwo) / a;
        if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
            if a > 0.0 {
                nl = nl.max(b);
            } else {
                nu = nu.min(b);
            }
        }
    }
    if matches!(var_type, VarType::Binary | VarType::Integer) {
        if nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + BOUND_TOL) {
            nl = (nl - INT_ROUND_TOL).ceil();
        }
        if nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - BOUND_TOL) {
            nu = (nu + INT_ROUND_TOL).floor();
        }
    }
    let imp_l = nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + 1e-7 * (1.0 + cur_l.abs()));
    let imp_u = nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - 1e-7 * (1.0 + cur_u.abs()));
    if imp_l || imp_u {
        Some((
            if imp_l { nl } else { cur_l },
            if imp_u { nu } else { cur_u },
        ))
    } else {
        None
    }
}

pub(super) fn tighten_var_domain(var_type: VarType, lb: f64, ub: f64) -> (f64, f64) {
    match var_type {
        VarType::Continuous => (lb, ub),
        VarType::Binary => (lb.max(0.0).ceil(), ub.min(1.0).floor()),
        VarType::Integer => (
            if lb.is_finite() {
                (lb - BOUND_TOL).ceil()
            } else {
                lb
            },
            if ub.is_finite() {
                (ub + BOUND_TOL).floor()
            } else {
                ub
            },
        ),
    }
}

pub(super) fn infeasible_output(
    problem: &MipProblem,
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    stats: PresolveStats,
) -> PresolveOutput {
    let n = problem.num_vars();
    PresolveOutput {
        status: PresolveStatus::Infeasible,
        reduced: MipProblem::new(
            problem.name.clone(),
            problem.obj_name.clone(),
            problem.obj_sense,
            problem.obj_offset,
            Vec::new(),
            Vec::new(),
        ),
        map: PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: Vec::new(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        },
        stats,
        fixed_solution: None,
        orig_lb,
        orig_ub,
        binary_conflicts: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::PresolveState;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn bin_var(i: usize) -> Variable {
        Variable {
            name: format!("x{i}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: 1.0,
        }
    }

    #[test]
    fn substitute_col_updates_col_rows_on_zero_entry_merge_small() {
        let vars = (0..3).map(bin_var).collect();
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
            vals: vec![1.0, 1.0, 1.0],
        }];
        let prob = MipProblem::new("p".into(), "o".into(), ObjSense::Minimize, 0.0, vars, rows);
        let Ok(mut st) = PresolveState::init(&prob, None) else {
            return;
        };
        st.row_vals[0][1] = 0.0;
        let Some(mut col_rows) =
            st.build_col_incidence_budgeted(usize::MAX, 1e-13, Budget::unbounded())
        else {
            return;
        };
        assert_eq!(col_rows[1], Vec::<usize>::new());

        st.substitute_col_in_rows(usize::MAX, 0, 0.0, &[(1, 1.0)], &mut col_rows, None);
        assert!(
            col_rows[1].contains(&0),
            "col_rows[1] missing row 0 after merging into zero entry"
        );
    }

    #[test]
    fn substitute_col_updates_col_rows_on_zero_entry_merge_large() {
        let n = 132usize;
        let vars = (0..n).map(bin_var).collect();
        let cols: Vec<ColIdx> = (0..n).map(|i| ColIdx(i as u32)).collect();
        let vals = vec![1.0; n];
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols,
            vals,
        }];
        let prob = MipProblem::new("p".into(), "o".into(), ObjSense::Minimize, 0.0, vars, rows);
        let Ok(mut st) = PresolveState::init(&prob, None) else {
            return;
        };
        st.row_vals[0][1] = 0.0;
        let Some(mut col_rows) =
            st.build_col_incidence_budgeted(usize::MAX, 1e-13, Budget::unbounded())
        else {
            return;
        };
        assert_eq!(col_rows[1], Vec::<usize>::new());

        let terms: Vec<(usize, f64)> = (1..18).map(|k| (k, 1.0)).collect();
        st.substitute_col_in_rows(usize::MAX, 0, 0.0, &terms, &mut col_rows, None);
        assert!(
            col_rows[1].contains(&0),
            "col_rows[1] missing row 0 after large-branch merge into zero entry"
        );
    }
}
