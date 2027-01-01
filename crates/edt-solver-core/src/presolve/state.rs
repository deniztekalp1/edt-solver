//! Shared mutable working state, activity/stamp utilities, and live `--features paranoia`
//! witness checking for MILP presolve passes.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::presolve::{
    BOUND_TOL, FEAS_TOL, LinearSub, MAX_EXPORTED_BINARY_CONFLICTS, PostsolveOp, PresolveMap,
    PresolveOutput, PresolveStats, PresolveStatus,
};
#[cfg(feature = "paranoia")]
use crate::problem::RowSense;
use crate::problem::{
    ConstraintRow, MipProblem, ObjSense, RowSense as ProbRowSense, VarType, Variable,
};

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
        match self {
            Self::Infeasible => false,
            Self::Changed => {
                *changed = true;
                true
            }
            Self::Unchanged => true,
        }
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
    pub(super) orig_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) impl_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) clique_conflicts: Vec<(usize, bool, usize, bool)>,
}

/// Advances a wrapping `u32` stamp counter, clearing `marks` on wraparound.
#[inline]
pub(super) fn next_stamp(cur: &mut u32, marks: &mut [u32]) -> u32 {
    *cur = cur.wrapping_add(1);
    if *cur == 0 {
        marks.fill(0);
        *cur = 1;
    }
    *cur
}

/// Returns `true` iff sorted slice `sub` is a subset of sorted slice `sup`.
#[inline]
pub(super) fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    let mut j = 0usize;
    for &x in sub {
        while j < sup.len() && sup[j] < x {
            j += 1;
        }
        if j == sup.len() || sup[j] != x {
            return false;
        }
        j += 1;
    }
    true
}

/// Lazily computes and caches [`RowActivity`] for row `r`.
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

/// Counts active, unfixed, un-substituted nonzero entries in row `r`.
#[inline]
pub(super) fn count_unfixed_nz(st: &PresolveState<'_>, r: usize) -> usize {
    st.row_cols[r]
        .iter()
        .zip(st.row_vals[r].iter())
        .filter(|&(&c, &a)| a != 0.0 && !st.substituted[c] && !st.is_fixed(c))
        .count()
}

/// Encodes a binary literal `x[col] == val` into a compact `u32` (`2*col` for `true`, `2*col+1` for `false`).
#[inline]
pub(super) const fn bin_lit(col: usize, val: bool) -> u32 {
    ((col as u32) << 1) | if val { 1 } else { 0 }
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

        #[cfg(feature = "paranoia")]
        let orig_debug_min_obj = debug_sol.map(|d| d.min_obj(problem));
        Ok(Self {
            problem,
            debug_sol: debug_sol.cloned(),
            #[cfg(feature = "paranoia")]
            orig_debug_min_obj,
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
        match self.problem.obj_sense {
            ObjSense::Minimize => 1.0,
            ObjSense::Maximize => -1.0,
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
        let obj_e = self.work_obj[elim];
        if obj_e != 0.0 {
            self.obj_offset += obj_e * offset;
            for &(k, w_k) in &terms {
                self.work_obj[k] += obj_e * w_k;
            }
            self.work_obj[elim] = 0.0;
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
        complement: bool,
        le_lbl: &str,
        ge_lbl: &str,
    ) {
        let (v1, rhs) = if complement { (1.0, 1.0) } else { (-1.0, 0.0) };
        self.active_rows.push(true);
        self.row_lhs.push(rhs);
        self.row_rhs.push(rhs);
        self.row_cols.push(vec![c0, c1]);
        self.row_vals.push(vec![1.0, v1]);
        let row_idx = self.active_rows.len() - 1;
        self.check_row_paranoia(row_idx, le_lbl, ge_lbl);
    }

    pub(super) fn prune_row_zeros(&mut self, r: usize) {
        let mut w = 0usize;
        for p in 0..self.row_cols[r].len() {
            if self.row_vals[r][p] != 0.0 {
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
                self.merge_sub_terms_large(r, coeff_e, terms, col_rows);
            } else {
                self.merge_sub_terms_small(r, coeff_e, terms, col_rows);
            }
            if let Some((le_lbl, ge_lbl)) = paranoia_labels {
                self.check_row_paranoia(r, le_lbl, ge_lbl);
            }
        }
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
            let c = self.row_cols[r][p];
            let old_v = self.row_vals[r][p];
            let (v, drop) = if let Ok(ti) = sorted_terms.binary_search_by_key(&c, |&(k, _)| k) {
                matched[ti] = true;
                let add = coeff_e * sorted_terms[ti].1;
                let merged = old_v + add;
                let cancel = old_v != 0.0
                    && add != 0.0
                    && self.is_safe_merged_zero(c, merged, old_v.abs().max(add.abs()));
                (merged, merged == 0.0 || cancel)
            } else {
                (old_v, old_v == 0.0)
            };
            if !drop {
                if old_v == 0.0 {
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
                let merged = old_v + add_k;
                if merged == 0.0
                    || (old_v != 0.0
                        && self.is_safe_merged_zero(k, merged, old_v.abs().max(add_k.abs())))
                {
                    self.row_cols[r].swap_remove(pos_k);
                    self.row_vals[r].swap_remove(pos_k);
                } else {
                    self.row_vals[r][pos_k] = merged;
                    if old_v == 0.0 {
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

    pub(super) fn into_infeasible(self) -> PresolveOutput {
        infeasible_output(self.problem, self.lb, self.ub, self.stats)
    }

    pub(super) fn finalize(mut self) -> PresolveOutput {
        self.verify_debug_witness("presolve_finalize");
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
                let val = self.fixed_val(j);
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

        let binary_conflicts = remap_binary_conflicts(
            [
                self.orig_conflicts.as_slice(),
                self.impl_conflicts.as_slice(),
                self.clique_conflicts.as_slice(),
            ],
            &orig_to_reduced,
            &reduced.vars,
            &map.reduced_to_orig,
            self.debug_sol.as_ref(),
        );
        let debug_sol = self.finalize_debug_sol(&map, &reduced);
        PresolveOutput {
            status: PresolveStatus::Reduced,
            reduced,
            map,
            stats: self.stats,
            fixed_solution: None,
            orig_lb: self.lb,
            orig_ub: self.ub,
            binary_conflicts,
            debug_sol,
            block_proj_cert: None,
        }
    }

    fn finalize_all_fixed(self, reduced: MipProblem, map: PresolveMap) -> PresolveOutput {
        let orig_vals = map.unmap_solution(&[]);
        let feasible = self.problem.rows.iter().all(|row| {
            row.sense == ProbRowSense::Free || {
                let act: f64 = row
                    .cols
                    .iter()
                    .zip(&row.vals)
                    .map(|(&c, &a)| a * orig_vals[c.as_usize()])
                    .sum();
                act >= row.lhs - FEAS_TOL && act <= row.rhs + FEAS_TOL
            }
        });
        if feasible {
            self.verify_solved_debug_witness(&orig_vals);
            let debug_sol = self
                .debug_sol
                .map(|d| d.with_orig_values(orig_vals.clone()));
            return PresolveOutput {
                status: PresolveStatus::Solved,
                reduced,
                map,
                stats: self.stats,
                fixed_solution: Some(orig_vals),
                orig_lb: self.lb,
                orig_ub: self.ub,
                binary_conflicts: Vec::new(),
                debug_sol,
                block_proj_cert: None,
            };
        }
        infeasible_output(self.problem, self.lb, self.ub, self.stats)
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
            let shift_b = |b: f64| if b.is_finite() { b - shift } else { b };
            let (new_lhs, new_rhs) = (shift_b(self.row_lhs[i]), shift_b(self.row_rhs[i]));

            if r_cols.is_empty() {
                if 0.0 < new_lhs - FEAS_TOL || 0.0 > new_rhs + FEAS_TOL {
                    return None;
                }
                self.stats.rows_removed += 1;
                continue;
            }

            let orig_row = self.problem.rows.get(i);
            let sense = match (new_lhs.is_finite(), new_rhs.is_finite()) {
                (true, true) if (new_rhs - new_lhs).abs() <= 1e-12 => ProbRowSense::Eq,
                (false, true) => ProbRowSense::Le,
                (true, false) => ProbRowSense::Ge,
                (true, true) => orig_row.map_or(ProbRowSense::Le, |r| r.sense),
                (false, false) => ProbRowSense::Free,
            };
            if sense == ProbRowSense::Free {
                self.stats.rows_removed += 1;
                continue;
            }

            let name = orig_row.map_or_else(|| format!("gf2_{i}"), |r| r.name.clone());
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

    pub(super) fn check_row_paranoia(&self, i: usize, le_label: &str, ge_label: &str) {
        if let Some(dbg) = self.debug_sol.as_ref() {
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

    /// Asserts (under `--features paranoia`) that the current transformed witness `x*'` satisfies
    /// all active variable domains/integrality, all active rows, and does not worsen the objective.
    pub(super) fn verify_debug_witness(&self, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            let Some(dbg) = self.debug_sol.as_ref() else {
                return;
            };
            let n = self.num_vars();
            for j in 0..n {
                if !self.substituted[j]
                    && let Some(&val) = dbg.values.get(j)
                {
                    assert_witness_var_domain(
                        self.var_types[j],
                        j,
                        val,
                        (self.lb[j], self.ub[j]),
                        dbg.tol,
                        context,
                    );
                }
            }
            for i in 0..self.active_rows.len() {
                if !self.active_rows[i] {
                    continue;
                }
                let mut act = 0.0_f64;
                let mut max_term = 0.0_f64;
                for (&c, &a) in self.row_cols[i].iter().zip(self.row_vals[i].iter()) {
                    if a == 0.0 {
                        continue;
                    }
                    assert!(
                        a == 0.0 || !self.substituted[c],
                        "PARANOIA: {context} active row {i} still references substituted col {c} (a={a})"
                    );
                    if let Some(&x) = dbg.values.get(c) {
                        let term = a * x;
                        act += term;
                        max_term = max_term.max(term.abs());
                    }
                }
                assert_row_bounds(
                    act,
                    max_term,
                    (self.row_lhs[i], self.row_rhs[i]),
                    dbg.tol,
                    &format!("{context} row {i}"),
                );
            }
            if let Some(orig_min) = self.orig_debug_min_obj
                && orig_min.is_finite()
            {
                let obj_sign = self.obj_sign();
                let mut obj = self.obj_offset;
                let mut obj_scale = 1.0_f64.max(self.obj_offset.abs()).max(orig_min.abs());
                for j in 0..n {
                    if !self.substituted[j]
                        && self.work_obj[j] != 0.0
                        && let Some(&x) = dbg.values.get(j)
                    {
                        let term = self.work_obj[j] * x;
                        obj += term;
                        obj_scale = obj_scale.max(term.abs());
                    }
                }
                let cur_min = obj_sign * obj;
                assert!(
                    cur_min <= orig_min + dbg.tol * obj_scale,
                    "PARANOIA: {context} worsened debug witness min_obj: {cur_min} > orig {orig_min}"
                );
            }
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = (self, context);
    }

    pub(super) fn verify_solved_debug_witness(&self, orig_vals: &[f64]) {
        #[cfg(feature = "paranoia")]
        if let Some(dbg) = self.debug_sol.as_ref() {
            assert_orig_solution_feasible(
                self.problem,
                orig_vals,
                dbg.tol,
                self.orig_debug_min_obj,
                "presolve_solved",
            );
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = (self, orig_vals);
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
            let orig_obj = self.problem.eval_obj(&orig_vals);
            let red_obj = reduced.eval_obj(&x_red);
            let sc = 1.0_f64.max(orig_obj.abs()).max(red_obj.abs());
            assert!(
                (orig_obj - red_obj).abs() <= dbg.tol * sc,
                "PARANOIA: presolve_finalize obj mismatch: orig={orig_obj} vs reduced={red_obj}"
            );
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = reduced;
        Some(dbg.clone().with_orig_values(orig_vals))
    }

    fn snap_witness_val(&mut self, j: usize, mut val: f64, is_int: bool, context: &str) {
        if is_int && (val - val.round()).abs() <= 1e-6 {
            val = val.round();
        }
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        if let Some(slot) = dbg.values.get_mut(j) {
            *slot = val;
        }
        #[cfg(feature = "paranoia")]
        assert_witness_var_domain(
            self.var_types[j],
            j,
            val,
            (self.lb[j], self.ub[j]),
            dbg.tol,
            context,
        );
        #[cfg(not(feature = "paranoia"))]
        let _ = context;
    }

    /// Moves `x*[j]` to `target` for a dual-valid fixing (dual locking or empty column).
    pub(super) fn witness_fix_var(&mut self, j: usize, target: f64, context: &str) {
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        #[cfg(feature = "paranoia")]
        if let Some(&val) = dbg.values.get(j) {
            assert_witness_var_domain(
                self.var_types[j],
                j,
                val,
                (self.lb[j], self.ub[j]),
                dbg.tol,
                context,
            );
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = context;
        if let Some(slot) = dbg.values.get_mut(j) {
            *slot = target;
        }
    }

    /// Updates `x*[j]` so row `r` holds with equality at `bound` (single-lock tightening).
    pub(super) fn witness_solve_row_for_col(
        &mut self,
        r: usize,
        j: usize,
        bound: f64,
        context: &str,
    ) {
        let Some(dbg) = self.debug_sol.as_ref() else {
            return;
        };
        let mut piv_a = 0.0_f64;
        let mut rest = 0.0_f64;
        for (&c, &a) in self.row_cols[r].iter().zip(self.row_vals[r].iter()) {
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
            let is_int = matches!(self.var_types[j], VarType::Binary | VarType::Integer);
            self.snap_witness_val(j, (bound - rest) / piv_a, is_int, context);
        }
    }

    /// Updates a binary witness when binary `elim` is dominated by `dom` and fixed to `0`.
    pub(super) fn witness_dom_binary_zero(&mut self, dom: usize, elim: usize) {
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        if elim < dbg.values.len() && dom < dbg.values.len() {
            if dbg.values[elim] > 0.5 {
                dbg.values[dom] = 1.0;
            }
            dbg.values[elim] = 0.0;
        }
    }

    /// Transfers `(x*[elim] - target_elim) * scale_elim_over_dom` onto dominating column `dom`.
    pub(super) fn witness_transfer_to_dom(
        &mut self,
        dom: usize,
        elim: usize,
        target_elim: f64,
        scale_elim_over_dom: f64,
        context: &str,
    ) {
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        if elim >= dbg.values.len() || dom >= dbg.values.len() {
            return;
        }
        let new_dom = dbg.values[dom] + scale_elim_over_dom * (dbg.values[elim] - target_elim);
        dbg.values[elim] = target_elim;
        let is_int = matches!(self.var_types[dom], VarType::Binary | VarType::Integer);
        self.snap_witness_val(dom, new_dom, is_int, context);
    }

    /// Sets `x*[elim] = offset + sum (w_k * x*[k])` before marking `elim` substituted.
    pub(super) fn witness_linear_sub(
        &mut self,
        elim: usize,
        offset: f64,
        terms: &[(usize, f64)],
        context: &str,
    ) {
        let Some(dbg) = self.debug_sol.as_ref() else {
            return;
        };
        let new_val = offset
            + terms
                .iter()
                .filter_map(|&(k, w_k)| dbg.values.get(k).map(|&x_k| w_k * x_k))
                .sum::<f64>();
        let is_int = matches!(self.var_types[elim], VarType::Binary | VarType::Integer);
        self.snap_witness_val(elim, new_val, is_int, context);
    }

    /// Merges `drop` into `keep` in the witness: `x*[keep] += scale * x*[drop]`, `x*[drop] = 0`.
    pub(super) fn witness_merge_parallel_cols(
        &mut self,
        keep: usize,
        drop: usize,
        scale: f64,
        is_int: bool,
        context: &str,
    ) {
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        if keep >= dbg.values.len() || drop >= dbg.values.len() {
            return;
        }
        let merged = dbg.values[keep] + scale * dbg.values[drop];
        dbg.values[drop] = 0.0;
        self.snap_witness_val(keep, merged, is_int, context);
    }
}

#[cfg(feature = "paranoia")]
fn assert_witness_var_domain(
    var_type: VarType,
    j: usize,
    val: f64,
    bounds: (f64, f64),
    tol: f64,
    context: &str,
) {
    let (lb, ub) = bounds;
    assert!(
        val.is_finite(),
        "PARANOIA: {context} non-finite debug witness on col {j}: x*={val}"
    );
    if lb.is_finite() {
        assert!(
            val + tol * 1.0_f64.max(lb.abs()) >= lb,
            "PARANOIA: {context} cut off debug witness on col {j}: x*={val} < lb={lb}"
        );
    }
    if ub.is_finite() {
        assert!(
            val - tol * 1.0_f64.max(ub.abs()) <= ub,
            "PARANOIA: {context} cut off debug witness on col {j}: x*={val} > ub={ub}"
        );
    }
    if matches!(var_type, VarType::Binary | VarType::Integer) {
        assert!(
            (val - val.round()).abs() <= tol.max(1e-5),
            "PARANOIA: {context} broke integrality on col {j}: x*={val}"
        );
    }
}

#[cfg(feature = "paranoia")]
fn assert_row_bounds(act: f64, max_term: f64, bounds: (f64, f64), tol: f64, label: &str) {
    let (lhs, rhs) = bounds;
    if lhs.is_finite() {
        let sc = 1.0_f64.max(lhs.abs()).max(max_term);
        assert!(
            act + tol * sc >= lhs,
            "PARANOIA: {label} violated LHS: act={act} < lhs={lhs}"
        );
    }
    if rhs.is_finite() {
        let sc = 1.0_f64.max(rhs.abs()).max(max_term);
        assert!(
            act - tol * sc <= rhs,
            "PARANOIA: {label} violated RHS: act={act} > rhs={rhs}"
        );
    }
}

#[cfg(feature = "paranoia")]
fn assert_orig_solution_feasible(
    problem: &MipProblem,
    vals: &[f64],
    tol: f64,
    orig_min_obj: Option<f64>,
    context: &str,
) {
    for (j, var) in problem.vars.iter().enumerate() {
        assert_witness_var_domain(var.var_type, j, vals[j], (var.lb, var.ub), tol, context);
    }
    for (i, row) in problem.rows.iter().enumerate() {
        if row.sense == RowSense::Free {
            continue;
        }
        let mut act = 0.0_f64;
        let mut max_term = 0.0_f64;
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            let term = a * vals[c.as_usize()];
            act += term;
            max_term = max_term.max(term.abs());
        }
        assert_row_bounds(
            act,
            max_term,
            (row.lhs, row.rhs),
            tol,
            &format!("{context} unmapped witness orig row {i}"),
        );
    }
    if let Some(orig_min) = orig_min_obj
        && orig_min.is_finite()
    {
        let obj_val = problem.eval_obj(vals);
        let cur_min = match problem.obj_sense {
            ObjSense::Minimize => obj_val,
            ObjSense::Maximize => -obj_val,
        };
        let sc = 1.0_f64.max(orig_min.abs()).max(cur_min.abs());
        assert!(
            cur_min <= orig_min + tol * sc,
            "PARANOIA: {context} unmapped witness worsened min_obj: {cur_min} > orig {orig_min}"
        );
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

pub(super) fn remap_binary_conflicts(
    sources: [&[(usize, bool, usize, bool)]; 3],
    orig_to_reduced: &[Option<usize>],
    reduced_vars: &[Variable],
    reduced_to_orig: &[usize],
    debug_sol: Option<&DebugSolution>,
) -> Vec<(usize, bool, usize, bool)> {
    let mut out = Vec::new();
    for src in sources {
        for &(c0, v0, c1, v1) in src {
            if let (Some(r0), Some(r1)) = (orig_to_reduced[c0], orig_to_reduced[c1])
                && r0 != r1
                && reduced_vars[r0].var_type == VarType::Binary
                && reduced_vars[r1].var_type == VarType::Binary
            {
                out.push(if r0 < r1 {
                    (r0, v0, r1, v1)
                } else {
                    (r1, v1, r0, v0)
                });
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out.truncate(MAX_EXPORTED_BINARY_CONFLICTS);
    if let Some(dbg) = debug_sol {
        for &(r0, v0, r1, v1) in &out {
            let (a0, a1, rhs) = match (v0, v1) {
                (true, true) => (1.0, 1.0, 1.0),
                (true, false) => (1.0, -1.0, 0.0),
                (false, true) => (-1.0, 1.0, 0.0),
                (false, false) => (-1.0, -1.0, -1.0),
            };
            dbg.check_le_cut(
                &[
                    ColIdx(reduced_to_orig[r0] as u32),
                    ColIdx(reduced_to_orig[r1] as u32),
                ],
                &[a0, a1],
                rhs,
                "presolve_export_binary_conflict",
            );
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
        debug_sol: None,
        block_proj_cert: None,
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
