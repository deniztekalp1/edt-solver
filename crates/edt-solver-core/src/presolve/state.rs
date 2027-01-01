//! Shared mutable working state, activity/stamp utilities, and live `--features paranoia`
//! witness checking for MILP presolve passes.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::presolve::{
    BOUND_TOL, BinaryConflict, FEAS_TOL, LinearSub, MAX_EXPORTED_BINARY_CONFLICTS, PostsolveOp,
    PresolveMap, PresolveOutput, PresolveStats, PresolveStatus,
};
#[cfg(feature = "paranoia")]
use crate::problem::RowSense;
use crate::problem::{
    ConstraintRow, MipProblem, ObjSense, RowSense as ProbRowSense, VarType, Variable,
};
use crate::row_activity::{bump_stamp, is_integral_var};

pub(super) use crate::row_activity::{RowActivity, compute_row_activity, implied_var_bounds};

/// Common outcome for presolve passes that can detect global infeasibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PassResult {
    Unchanged,
    Changed,
    Infeasible,
}

impl PassResult {
    #[inline]
    pub(super) const fn from_bool(changed: bool) -> Self {
        if changed {
            Self::Changed
        } else {
            Self::Unchanged
        }
    }

    #[inline]
    pub(super) fn fold(self, changed: &mut bool) -> bool {
        *changed |= self == Self::Changed;
        self != Self::Infeasible
    }
}

/// Shared working state mutated across presolve passes.
pub(super) struct PresolveState<'a> {
    pub(super) problem: &'a MipProblem,
    pub(super) debug_sol: Option<DebugSolution>,
    #[cfg(feature = "paranoia")]
    pub(super) orig_debug_min_obj: Option<f64>,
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
    pub(super) orig_conflicts: Vec<BinaryConflict>,
    pub(super) impl_conflicts: Vec<BinaryConflict>,
    pub(super) clique_conflicts: Vec<BinaryConflict>,
}

#[inline]
pub(super) fn next_stamp(cur: &mut u32, marks: &mut [u32]) -> u32 {
    bump_stamp(cur, marks, 0)
}

#[inline]
pub(super) fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    let mut j = 0;
    sub.iter().all(|&x| {
        while j < sup.len() && sup[j] < x {
            j += 1;
        }
        let hit = sup.get(j) == Some(&x);
        j += usize::from(hit);
        hit
    })
}

#[inline]
pub(super) fn get_row_act(
    st: &PresolveState<'_>,
    r: usize,
    cache: &mut [Option<RowActivity>],
) -> RowActivity {
    *cache[r].get_or_insert_with(|| {
        compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub)
    })
}

#[inline]
pub(super) fn count_unfixed_nz(st: &PresolveState<'_>, r: usize) -> usize {
    st.row_cols[r]
        .iter()
        .zip(&st.row_vals[r])
        .filter(|&(&c, &a)| a != 0.0 && !st.substituted[c] && !st.is_fixed(c))
        .count()
}

#[inline]
pub(super) const fn bin_lit(col: usize, val: bool) -> u32 {
    ((col as u32) << 1) | val as u32
}
#[inline]
pub(super) const fn lit_pos(col: usize) -> usize {
    col << 1
}
#[inline]
pub(super) const fn lit_neg(col: usize) -> usize {
    (col << 1) | 1
}

impl<'a> PresolveState<'a> {
    pub(super) fn init(
        problem: &'a MipProblem,
        debug_sol: Option<&'a DebugSolution>,
    ) -> Result<Self, Box<PresolveOutput>> {
        let (n, stats) = (problem.num_vars(), PresolveStats::default());
        let (mut lb, mut ub) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        for (j, var) in problem.vars.iter().enumerate() {
            let (l, u) = tighten_var_domain(var.var_type, var.lb, var.ub);
            if l > u + BOUND_TOL {
                return Err(Box::new(infeasible_output(problem, lb, ub, stats)));
            }
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(ColIdx(j as u32), l, u, "presolve_init_domain");
            }
            (lb[j], ub[j]) = (l, u);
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
            debug_sol: debug_sol.cloned(),
            #[cfg(feature = "paranoia")]
            orig_debug_min_obj: debug_sol.map(|d| d.min_obj(problem)),
            stats,
            lb,
            ub,
            var_types: problem.vars.iter().map(|v| v.var_type).collect(),
            active_rows: rows.iter().map(|r| r.sense != ProbRowSense::Free).collect(),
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
        if is_integral_var(self.var_types[j]) {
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
        (0..self.active_rows.len())
            .filter(|&i| self.active_rows[i])
            .map(|i| count_unfixed_nz(self, i))
            .sum()
    }

    pub(super) fn build_col_incidence_budgeted(
        &self,
        max_row_len: usize,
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
                if a != 0.0 && !self.substituted[j] {
                    col_rows[j].push(i);
                }
            }
        }
        Some(col_rows)
    }

    #[inline]
    pub(super) fn is_safe_merged_zero(&self, col: usize, merged: f64, scale: f64) -> bool {
        merged == 0.0
            || (merged.abs() <= 1e-13 * scale
                && self.lb[col].is_finite()
                && self.ub[col].is_finite()
                && merged.abs() * self.lb[col].abs().max(self.ub[col].abs()) <= 1e-11)
    }

    #[inline]
    pub(super) fn obj_sign(&self) -> f64 {
        if self.problem.obj_sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        }
    }

    pub(super) fn commit_linear_sub(
        &mut self,
        skip_row: usize,
        elim: usize,
        offset: f64,
        terms: Vec<(usize, f64)>,
        col_rows: &mut [Vec<usize>],
        paranoia_labels: Option<(&str, &str)>,
    ) {
        let obj_e = std::mem::replace(&mut self.work_obj[elim], 0.0);
        if obj_e != 0.0 {
            self.obj_offset += obj_e * offset;
            for &(k, w_k) in &terms {
                self.work_obj[k] += obj_e * w_k;
            }
        }
        self.substituted[elim] = true;
        self.stats.vars_substituted += 1;
        self.substitute_col_in_rows(skip_row, elim, offset, &terms, col_rows, paranoia_labels);
        self.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
            elim_orig: elim,
            offset,
            terms,
        }));
    }

    pub(super) fn add_binary_eq_row(
        &mut self,
        c0: usize,
        c1: usize,
        comp: bool,
        le: &str,
        ge: &str,
    ) {
        let (v1, rhs) = if comp { (1.0, 1.0) } else { (-1.0, 0.0) };
        self.active_rows.push(true);
        self.row_lhs.push(rhs);
        self.row_rhs.push(rhs);
        self.row_cols.push(vec![c0, c1]);
        self.row_vals.push(vec![1.0, v1]);
        self.check_row_paranoia(self.active_rows.len() - 1, le, ge);
    }

    pub(super) fn prune_row_zeros(&mut self, r: usize) {
        let (cols, vals) = (&mut self.row_cols[r], &mut self.row_vals[r]);
        let mut w = 0;
        for p in 0..cols.len() {
            if vals[p] != 0.0 {
                (cols[w], vals[w]) = (cols[p], vals[p]);
                w += 1;
            }
        }
        cols.truncate(w);
        vals.truncate(w);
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
        for r in std::mem::take(&mut col_rows[elim]) {
            if r == skip_row || !self.active_rows[r] {
                continue;
            }
            let Some(pos_e) = self.row_cols[r].iter().position(|&c| c == elim) else {
                continue;
            };
            let coeff_e = self.row_vals[r][pos_e];
            self.row_cols[r].swap_remove(pos_e);
            self.row_vals[r].swap_remove(pos_e);
            for side in [&mut self.row_lhs[r], &mut self.row_rhs[r]] {
                if side.is_finite() {
                    *side -= coeff_e * offset;
                }
            }
            if terms.len() >= 16 && self.row_cols[r].len() >= 128 {
                self.merge_sub_terms_large(r, coeff_e, terms, col_rows);
            } else {
                self.merge_sub_terms_small(r, coeff_e, terms, col_rows);
            }
            if let Some((le_lbl, ge_lbl)) = paranoia_labels {
                self.check_row_paranoia(r, le_lbl, ge_lbl);
            }
        }
    }

    #[inline]
    fn merge_coeff(&self, col: usize, old_v: f64, add: f64) -> Option<f64> {
        let merged = old_v + add;
        let cancel = old_v != 0.0
            && add != 0.0
            && self.is_safe_merged_zero(col, merged, old_v.abs().max(add.abs()));
        (merged != 0.0 && !cancel).then_some(merged)
    }

    fn merge_sub_terms_large(
        &mut self,
        r: usize,
        coeff_e: f64,
        terms: &[(usize, f64)],
        col_rows: &mut [Vec<usize>],
    ) {
        let mut sorted_terms: Vec<(usize, f64)> = terms.to_vec();
        sorted_terms.sort_unstable_by_key(|&(k, _)| k);
        let mut matched = vec![false; sorted_terms.len()];
        let mut w = 0usize;
        for p in 0..self.row_cols[r].len() {
            let (c, old_v) = (self.row_cols[r][p], self.row_vals[r][p]);
            let kept = if let Ok(ti) = sorted_terms.binary_search_by_key(&c, |&(k, _)| k) {
                matched[ti] = true;
                self.merge_coeff(c, old_v, coeff_e * sorted_terms[ti].1)
            } else {
                (old_v != 0.0).then_some(old_v)
            };
            if let Some(v) = kept {
                if old_v == 0.0 {
                    col_rows[c].push(r);
                }
                (self.row_cols[r][w], self.row_vals[r][w]) = (c, v);
                w += 1;
            }
        }
        self.row_cols[r].truncate(w);
        self.row_vals[r].truncate(w);
        for (ti, &(k, w_k)) in sorted_terms.iter().enumerate() {
            let add_k = coeff_e * w_k;
            if !matched[ti] && add_k != 0.0 {
                self.row_cols[r].push(k);
                self.row_vals[r].push(add_k);
                col_rows[k].push(r);
            }
        }
    }

    fn merge_sub_terms_small(
        &mut self,
        r: usize,
        coeff_e: f64,
        terms: &[(usize, f64)],
        col_rows: &mut [Vec<usize>],
    ) {
        for &(k, w_k) in terms {
            let add_k = coeff_e * w_k;
            if add_k == 0.0 {
                continue;
            }
            if let Some(pos_k) = self.row_cols[r].iter().position(|&c| c == k) {
                let old_v = self.row_vals[r][pos_k];
                if let Some(merged) = self.merge_coeff(k, old_v, add_k) {
                    self.row_vals[r][pos_k] = merged;
                    if old_v == 0.0 {
                        col_rows[k].push(r);
                    }
                } else {
                    self.row_cols[r].swap_remove(pos_k);
                    self.row_vals[r].swap_remove(pos_k);
                }
            } else {
                self.row_cols[r].push(k);
                self.row_vals[r].push(add_k);
                col_rows[k].push(r);
            }
        }
    }

    pub(super) fn into_infeasible(self) -> PresolveOutput {
        infeasible_output(self.problem, self.lb, self.ub, self.stats)
    }

    pub(super) fn finalize(mut self) -> PresolveOutput {
        self.verify_debug_witness("presolve_finalize");
        let n = self.num_vars();
        let (mut fixed_values, mut orig_to_reduced) = (vec![None; n], vec![None; n]);
        let (mut reduced_to_orig, mut reduced_vars) = (Vec::new(), Vec::new());

        for j in 0..n {
            if self.substituted[j] {
                continue;
            }
            if self.lb[j] > self.ub[j] + BOUND_TOL {
                return self.into_infeasible();
            }
            if self.is_fixed(j) {
                let val = self.fixed_val(j);
                fixed_values[j] = Some(val);
                self.obj_offset += self.work_obj[j] * val;
                self.stats.vars_fixed += 1;
            } else {
                orig_to_reduced[j] = Some(reduced_vars.len());
                reduced_to_orig.push(j);
                reduced_vars.push(Variable {
                    name: self.problem.vars[j].name.clone(),
                    var_type: self.var_types[j],
                    lb: self.lb[j],
                    ub: self.ub[j],
                    obj: self.work_obj[j],
                });
            }
        }

        let Some(reduced_rows) = self.build_reduced_rows(&fixed_values, &orig_to_reduced) else {
            return self.into_infeasible();
        };
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig,
            fixed_values,
            postsolve_ops: std::mem::take(&mut self.postsolve_ops),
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
            return self.finalize_all_fixed(reduced, map);
        }
        let conflicts = remap_binary_conflicts(
            [
                &self.orig_conflicts,
                &self.impl_conflicts,
                &self.clique_conflicts,
            ],
            &orig_to_reduced,
            &reduced.vars,
            &map.reduced_to_orig,
            self.debug_sol.as_ref(),
        );
        let debug_sol = self.finalize_debug_sol(&map, &reduced);
        PresolveOutput::build(
            PresolveStatus::Reduced,
            (reduced, map),
            self.stats,
            (self.lb, self.ub),
            (None, conflicts),
            debug_sol,
        )
    }

    fn finalize_all_fixed(self, reduced: MipProblem, map: PresolveMap) -> PresolveOutput {
        let orig_vals = map.unmap_solution(&[]);
        let row_ok = |r: &ConstraintRow| {
            let act: f64 = r
                .cols
                .iter()
                .zip(&r.vals)
                .map(|(&c, &a)| a * orig_vals[c.as_usize()])
                .sum();
            act >= r.lhs - FEAS_TOL && act <= r.rhs + FEAS_TOL
        };
        if !self
            .problem
            .rows
            .iter()
            .filter(|r| r.sense != ProbRowSense::Free)
            .all(row_ok)
        {
            return infeasible_output(self.problem, self.lb, self.ub, self.stats);
        }
        #[cfg(feature = "paranoia")]
        if let Some(dbg) = self.debug_sol.as_ref() {
            assert_orig_solution_feasible(
                self.problem,
                &orig_vals,
                dbg.tol,
                self.orig_debug_min_obj,
                "presolve_solved",
            );
        }
        let dbg = self
            .debug_sol
            .map(|d| d.with_orig_values(orig_vals.clone()));
        PresolveOutput::build(
            PresolveStatus::Solved,
            (reduced, map),
            self.stats,
            (self.lb, self.ub),
            (Some(orig_vals), Vec::new()),
            dbg,
        )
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
            let (mut shift, mut cols, mut vals) = (0.0_f64, Vec::new(), Vec::new());
            for (&orig_j, &a) in self.row_cols[i].iter().zip(&self.row_vals[i]) {
                if a == 0.0 {
                    continue;
                }
                if let Some(fval) = fixed_values[orig_j] {
                    shift += a * fval;
                } else if let Some(red_j) = orig_to_reduced[orig_j] {
                    cols.push(ColIdx(red_j as u32));
                    vals.push(a);
                }
            }
            let shift_b = |b: f64| if b.is_finite() { b - shift } else { b };
            let (lhs, rhs) = (shift_b(self.row_lhs[i]), shift_b(self.row_rhs[i]));
            if cols.is_empty() {
                if 0.0 < lhs - FEAS_TOL || 0.0 > rhs + FEAS_TOL {
                    return None;
                }
                self.stats.rows_removed += 1;
                continue;
            }
            let orig_row = self.problem.rows.get(i);
            let sense = match (lhs.is_finite(), rhs.is_finite()) {
                (true, true) if (rhs - lhs).abs() <= 1e-12 => ProbRowSense::Eq,
                (false, true) => ProbRowSense::Le,
                (true, false) => ProbRowSense::Ge,
                (true, true) => orig_row.map_or(ProbRowSense::Le, |r| r.sense),
                (false, false) => {
                    self.stats.rows_removed += 1;
                    continue;
                }
            };
            reduced_rows.push(ConstraintRow {
                name: orig_row.map_or_else(|| format!("gf2_{i}"), |r| r.name.clone()),
                sense,
                lhs,
                rhs,
                cols,
                vals,
            });
        }
        Some(reduced_rows)
    }

    pub(super) fn check_row_paranoia(&self, i: usize, le_label: &str, ge_label: &str) {
        let Some(dbg) = self.debug_sol.as_ref() else {
            return;
        };
        let c_idxs: Vec<ColIdx> = self.row_cols[i].iter().map(|&c| ColIdx(c as u32)).collect();
        if self.row_rhs[i].is_finite() {
            dbg.check_le_cut(&c_idxs, &self.row_vals[i], self.row_rhs[i], le_label);
        }
        if self.row_lhs[i].is_finite() {
            let neg_v: Vec<f64> = self.row_vals[i].iter().map(|&v| -v).collect();
            dbg.check_le_cut(&c_idxs, &neg_v, -self.row_lhs[i], ge_label);
        }
    }

    fn assert_var_domain(&self, j: usize, val: f64, tol: f64, ctx: &str) {
        #[cfg(feature = "paranoia")]
        assert_witness_var_domain(
            self.var_types[j],
            j,
            val,
            (self.lb[j], self.ub[j]),
            tol,
            ctx,
        );
        #[cfg(not(feature = "paranoia"))]
        let _ = (self, j, val, tol, ctx);
    }

    /// Asserts (under `--features paranoia`) that the current transformed witness `x*'` satisfies
    /// all active variable domains/integrality, all active rows, and does not worsen the objective.
    pub(super) fn verify_debug_witness(&self, ctx: &str) {
        #[cfg(feature = "paranoia")]
        if let Some(dbg) = self.debug_sol.as_ref() {
            let n = self.num_vars();
            for j in 0..n {
                if !self.substituted[j]
                    && let Some(&val) = dbg.values.get(j)
                {
                    self.assert_var_domain(j, val, dbg.tol, ctx);
                }
            }
            for i in 0..self.active_rows.len() {
                if !self.active_rows[i] {
                    continue;
                }
                let terms = self.row_cols[i].iter().copied().zip(self.row_vals[i].iter().copied()).filter(|&(_, a)| a != 0.0).inspect(|&(c, a)| {
                    assert!(!self.substituted[c], "PARANOIA: {ctx} active row {i} still references substituted col {c} (a={a})");
                });
                let lbl = format!("{ctx} row {i}");
                assert_row_terms_ok(
                    terms,
                    &dbg.values,
                    (self.row_lhs[i], self.row_rhs[i]),
                    dbg.tol,
                    &lbl,
                );
            }
            if self.orig_debug_min_obj.is_some_and(f64::is_finite) {
                let (mut obj, mut sc) = (self.obj_offset, 1.0_f64.max(self.obj_offset.abs()));
                for j in 0..n {
                    if !self.substituted[j]
                        && self.work_obj[j] != 0.0
                        && let Some(&x) = dbg.values.get(j)
                    {
                        let term = self.work_obj[j] * x;
                        obj += term;
                        sc = sc.max(term.abs());
                    }
                }
                assert_min_obj_ok(
                    self.orig_debug_min_obj,
                    self.obj_sign() * obj,
                    sc,
                    dbg.tol,
                    ctx,
                );
            }
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = (self, ctx);
    }

    pub(super) fn finalize_debug_sol(
        &self,
        map: &PresolveMap,
        reduced: &MipProblem,
    ) -> Option<DebugSolution> {
        let dbg = self.debug_sol.as_ref()?;
        let x_red: Vec<f64> = map
            .reduced_to_orig
            .iter()
            .map(|&j| dbg.values.get(j).copied().unwrap_or(0.0))
            .collect();
        let orig_vals = map.unmap_solution(&x_red);
        #[cfg(feature = "paranoia")]
        {
            assert_orig_solution_feasible(
                self.problem,
                &orig_vals,
                dbg.tol,
                self.orig_debug_min_obj,
                "presolve_finalize_unmap",
            );
            let (o, r) = (self.problem.eval_obj(&orig_vals), reduced.eval_obj(&x_red));
            assert!(
                (o - r).abs() <= dbg.tol * 1.0_f64.max(o.abs()).max(r.abs()),
                "PARANOIA: presolve_finalize obj mismatch: orig={o} vs reduced={r}"
            );
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = reduced;
        Some(dbg.clone().with_orig_values(orig_vals))
    }

    fn snap_witness_val(&mut self, j: usize, mut val: f64, is_int: bool, ctx: &str) {
        if is_int && (val - val.round()).abs() <= 1e-6 {
            val = val.round();
        }
        if let Some(dbg) = self.debug_sol.as_mut() {
            let tol = dbg.tol;
            if let Some(slot) = dbg.values.get_mut(j) {
                *slot = val;
            }
            self.assert_var_domain(j, val, tol, ctx);
        }
    }

    pub(super) fn witness_fix_var(&mut self, j: usize, target: f64, ctx: &str) {
        if let Some(dbg) = self.debug_sol.as_mut() {
            let (old, tol) = (dbg.values.get(j).copied(), dbg.tol);
            if let Some(slot) = dbg.values.get_mut(j) {
                *slot = target;
            }
            if let Some(val) = old {
                self.assert_var_domain(j, val, tol, ctx);
            }
        }
    }

    /// Updates `x*[j]` so row `r` holds with equality at `bound` (single-lock tightening).
    pub(super) fn witness_solve_row_for_col(&mut self, r: usize, j: usize, bnd: f64, ctx: &str) {
        let Some(dbg) = self.debug_sol.as_ref() else {
            return;
        };
        let (mut piv_a, mut rest) = (0.0_f64, 0.0_f64);
        for (&c, &a) in self.row_cols[r].iter().zip(&self.row_vals[r]) {
            if a == 0.0 || self.substituted[c] {
                continue;
            }
            if c == j {
                piv_a += a;
            } else if let Some(&x) = dbg.values.get(c) {
                rest += a * x;
            }
        }
        if piv_a.abs() > 1e-13 {
            let is_int = is_integral_var(self.var_types[j]);
            self.snap_witness_val(j, (bnd - rest) / piv_a, is_int, ctx);
        }
    }

    /// Updates a binary witness when binary `elim` is dominated by `dom` and fixed to `0`.
    pub(super) fn witness_dom_binary_zero(&mut self, dom: usize, elim: usize) {
        if let Some(dbg) = self.debug_sol.as_mut()
            && elim < dbg.values.len()
            && dom < dbg.values.len()
        {
            if dbg.values[elim] > 0.5 {
                dbg.values[dom] = 1.0;
            }
            dbg.values[elim] = 0.0;
        }
    }

    fn witness_shift(&mut self, (k, e): (usize, usize), t: f64, s: f64, is_int: bool, ctx: &str) {
        if let Some(dbg) = self.debug_sol.as_mut()
            && e < dbg.values.len()
            && k < dbg.values.len()
        {
            let new_k = dbg.values[k] + s * (dbg.values[e] - t);
            dbg.values[e] = t;
            self.snap_witness_val(k, new_k, is_int, ctx);
        }
    }

    /// Transfers `(x*[elim] - target_elim) * scale_elim_over_dom` onto dominating column `dom`.
    pub(super) fn witness_transfer_to_dom(
        &mut self,
        d: usize,
        e: usize,
        t: f64,
        s: f64,
        ctx: &str,
    ) {
        self.witness_shift((d, e), t, s, is_integral_var(self.var_types[d]), ctx);
    }

    /// Sets `x*[elim] = offset + sum (w_k * x*[k])` before marking `elim` substituted.
    pub(super) fn witness_linear_sub(
        &mut self,
        e: usize,
        off: f64,
        ts: &[(usize, f64)],
        ctx: &str,
    ) {
        let Some(dbg) = self.debug_sol.as_ref() else {
            return;
        };
        let v = off
            + ts.iter()
                .filter_map(|&(k, w)| dbg.values.get(k).map(|&x| w * x))
                .sum::<f64>();
        self.snap_witness_val(e, v, is_integral_var(self.var_types[e]), ctx);
    }

    /// Merges `drop` into `keep` in the witness: `x*[keep] += scale * x*[drop]`, `x*[drop] = 0`.
    pub(super) fn witness_merge_parallel_cols(
        &mut self,
        k: usize,
        d: usize,
        s: f64,
        int: bool,
        ctx: &str,
    ) {
        self.witness_shift((k, d), 0.0, s, int, ctx);
    }
}

#[cfg(feature = "paranoia")]
fn assert_min_obj_ok(orig_min: Option<f64>, cur_min: f64, scale: f64, tol: f64, label: &str) {
    if let Some(orig) = orig_min.filter(|v| v.is_finite()) {
        let sc = scale.max(orig.abs()).max(cur_min.abs());
        assert!(
            cur_min <= orig + tol * sc,
            "PARANOIA: {label} worsened debug witness min_obj: {cur_min} > orig {orig}"
        );
    }
}

#[cfg(feature = "paranoia")]
fn assert_witness_var_domain(
    vt: VarType,
    j: usize,
    val: f64,
    (lb, ub): (f64, f64),
    tol: f64,
    ctx: &str,
) {
    let sc = |v: f64| tol * 1.0_f64.max(v.abs());
    assert!(
        val.is_finite(),
        "PARANOIA: {ctx} non-finite debug witness on col {j}: x*={val}"
    );
    assert!(
        !lb.is_finite() || val + sc(lb) >= lb,
        "PARANOIA: {ctx} cut off debug witness on col {j}: x*={val} < lb={lb}"
    );
    assert!(
        !ub.is_finite() || val - sc(ub) <= ub,
        "PARANOIA: {ctx} cut off debug witness on col {j}: x*={val} > ub={ub}"
    );
    assert!(
        !is_integral_var(vt) || (val - val.round()).abs() <= tol.max(1e-5),
        "PARANOIA: {ctx} broke integrality on col {j}: x*={val}"
    );
}

#[cfg(feature = "paranoia")]
fn assert_row_terms_ok(
    terms: impl Iterator<Item = (usize, f64)>,
    vals: &[f64],
    (lhs, rhs): (f64, f64),
    tol: f64,
    lbl: &str,
) {
    let (mut act, mut max_t) = (0.0_f64, 0.0_f64);
    for (c, a) in terms {
        if let Some(&x) = vals.get(c) {
            let t = a * x;
            act += t;
            max_t = max_t.max(t.abs());
        }
    }
    let sc = |v: f64| tol * 1.0_f64.max(v.abs()).max(max_t);
    assert!(
        !lhs.is_finite() || act + sc(lhs) >= lhs,
        "PARANOIA: {lbl} violated LHS: act={act} < lhs={lhs}"
    );
    assert!(
        !rhs.is_finite() || act - sc(rhs) <= rhs,
        "PARANOIA: {lbl} violated RHS: act={act} > rhs={rhs}"
    );
}

#[cfg(feature = "paranoia")]
fn assert_orig_solution_feasible(
    problem: &MipProblem,
    vals: &[f64],
    tol: f64,
    orig_min: Option<f64>,
    ctx: &str,
) {
    for (j, v) in problem.vars.iter().enumerate() {
        assert_witness_var_domain(v.var_type, j, vals[j], (v.lb, v.ub), tol, ctx);
    }
    for (i, r) in problem.rows.iter().enumerate() {
        if r.sense != RowSense::Free {
            let terms = r
                .cols
                .iter()
                .map(|c| c.as_usize())
                .zip(r.vals.iter().copied());
            let lbl = format!("{ctx} unmapped witness orig row {i}");
            assert_row_terms_ok(terms, vals, (r.lhs, r.rhs), tol, &lbl);
        }
    }
    let cur = crate::reformulate::lattice::to_min_val(problem.obj_sense, problem.eval_obj(vals));
    assert_min_obj_ok(orig_min, cur, 1.0, tol, &format!("{ctx} unmapped witness"));
}

pub(super) fn tighten_var_domain(var_type: VarType, lb: f64, ub: f64) -> (f64, f64) {
    let snap = |v: f64, d: f64, f: fn(f64) -> f64| if v.is_finite() { f(v + d) } else { v };
    match var_type {
        VarType::Continuous => (lb, ub),
        VarType::Binary => (lb.max(0.0).ceil(), ub.min(1.0).floor()),
        VarType::Integer => (
            snap(lb, -BOUND_TOL, f64::ceil),
            snap(ub, BOUND_TOL, f64::floor),
        ),
    }
}

pub(super) fn remap_binary_conflicts(
    sources: [&[BinaryConflict]; 3],
    orig_to_reduced: &[Option<usize>],
    reduced_vars: &[Variable],
    reduced_to_orig: &[usize],
    debug_sol: Option<&DebugSolution>,
) -> Vec<BinaryConflict> {
    let mut out: Vec<_> = sources
        .into_iter()
        .flatten()
        .filter_map(|&(c0, v0, c1, v1)| {
            let (r0, r1) = (orig_to_reduced[c0]?, orig_to_reduced[c1]?);
            (r0 != r1
                && reduced_vars[r0].var_type == VarType::Binary
                && reduced_vars[r1].var_type == VarType::Binary)
                .then_some(if r0 < r1 {
                    (r0, v0, r1, v1)
                } else {
                    (r1, v1, r0, v0)
                })
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out.truncate(MAX_EXPORTED_BINARY_CONFLICTS);
    if let Some(dbg) = debug_sol {
        for &(r0, v0, r1, v1) in &out {
            let (a0, a1) = (if v0 { 1.0 } else { -1.0 }, if v1 { 1.0 } else { -1.0 });
            let rhs = f64::from(u8::from(v0) + u8::from(v1)) - 1.0;
            let cols = [
                ColIdx(reduced_to_orig[r0] as u32),
                ColIdx(reduced_to_orig[r1] as u32),
            ];
            dbg.check_le_cut(&cols, &[a0, a1], rhs, "presolve_export_binary_conflict");
        }
    }
    out
}

pub(super) fn infeasible_output(
    problem: &MipProblem,
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    stats: PresolveStats,
) -> PresolveOutput {
    let n = problem.num_vars();
    let empty = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        Vec::new(),
        Vec::new(),
    );
    let map = PresolveMap {
        orig_num_vars: n,
        reduced_to_orig: Vec::new(),
        fixed_values: vec![None; n],
        postsolve_ops: Vec::new(),
    };
    PresolveOutput::build(
        PresolveStatus::Infeasible,
        (empty, map),
        stats,
        (orig_lb, orig_ub),
        (None, Vec::new()),
        None,
    )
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
        let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, Budget::unbounded())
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
        let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, Budget::unbounded())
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

    #[cfg(feature = "paranoia")]
    mod paranoia_witness_tests {
        use super::*;
        use crate::paranoia::DebugSolution;

        fn tiny_bin_prob() -> MipProblem {
            MipProblem::new(
                "witness_unit".into(),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                vec![
                    Variable {
                        name: "x0".into(),
                        var_type: VarType::Binary,
                        lb: 0.0,
                        ub: 1.0,
                        obj: 2.0,
                    },
                    Variable {
                        name: "x1".into(),
                        var_type: VarType::Binary,
                        lb: 0.0,
                        ub: 1.0,
                        obj: 5.0,
                    },
                ],
                vec![ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                }],
            )
        }

        #[test]
        #[should_panic(expected = "PARANOIA: bad_row row 0 violated LHS")]
        fn verify_debug_witness_catches_violated_row() {
            let prob = tiny_bin_prob();
            let dbg = DebugSolution::new(vec![1.0, 0.0], 1e-6);
            let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
                return;
            };
            if let Some(d) = st.debug_sol.as_mut() {
                d.values[0] = 0.0;
            }
            st.verify_debug_witness("bad_row");
        }

        #[test]
        #[should_panic(expected = "PARANOIA: bad_obj worsened debug witness min_obj")]
        fn verify_debug_witness_catches_worsened_objective() {
            let prob = tiny_bin_prob();
            let dbg = DebugSolution::new(vec![1.0, 0.0], 1e-6);
            let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
                return;
            };
            if let Some(d) = st.debug_sol.as_mut() {
                d.values = vec![0.0, 1.0];
            }
            st.verify_debug_witness("bad_obj");
        }

        #[test]
        #[should_panic(expected = "PARANOIA: bad_int broke integrality")]
        fn verify_debug_witness_catches_broken_integrality() {
            let prob = tiny_bin_prob();
            let dbg = DebugSolution::new(vec![1.0, 0.0], 1e-6);
            let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
                return;
            };
            if let Some(d) = st.debug_sol.as_mut() {
                d.values = vec![0.5, 0.5];
            }
            st.verify_debug_witness("bad_int");
        }
    }
}
