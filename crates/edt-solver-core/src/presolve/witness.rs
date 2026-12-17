//! Live `--features paranoia` witness transformation and invariant checking for dual reductions.

use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::presolve::state::PresolveState;
use crate::problem::{MipProblem, VarType};
#[cfg(feature = "paranoia")]
use crate::problem::{ObjSense, RowSense};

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
        let sc = 1.0_f64.max(lb.abs());
        assert!(
            val + tol * sc >= lb,
            "PARANOIA: {context} cut off debug witness on col {j}: x*={val} < lb={lb}"
        );
    }
    if ub.is_finite() {
        let sc = 1.0_f64.max(ub.abs());
        assert!(
            val - tol * sc <= ub,
            "PARANOIA: {context} cut off debug witness on col {j}: x*={val} > ub={ub}"
        );
    }
    if matches!(var_type, VarType::Binary | VarType::Integer) {
        let int_tol = tol.max(1e-5);
        assert!(
            (val - val.round()).abs() <= int_tol,
            "PARANOIA: {context} broke integrality on col {j}: x*={val}"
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
        if row.lhs.is_finite() {
            let sc = 1.0_f64.max(row.lhs.abs()).max(max_term);
            assert!(
                act + tol * sc >= row.lhs,
                "PARANOIA: {context} unmapped witness violated orig row {i} LHS: act={act} < lhs={}",
                row.lhs
            );
        }
        if row.rhs.is_finite() {
            let sc = 1.0_f64.max(row.rhs.abs()).max(max_term);
            assert!(
                act - tol * sc <= row.rhs,
                "PARANOIA: {context} unmapped witness violated orig row {i} RHS: act={act} > rhs={}",
                row.rhs
            );
        }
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

impl PresolveState<'_> {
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
    /// all active variable domains/integrality, all active rows, and does not worsen the original
    /// canonical minimization objective.
    pub(super) fn verify_debug_witness(&self, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            let Some(dbg) = self.debug_sol.as_ref() else {
                return;
            };
            let n = self.num_vars();
            for j in 0..n {
                if self.substituted[j] {
                    continue;
                }
                let Some(&val) = dbg.values.get(j) else {
                    continue;
                };
                assert_witness_var_domain(
                    self.var_types[j],
                    j,
                    val,
                    (self.lb[j], self.ub[j]),
                    dbg.tol,
                    context,
                );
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
                        a.abs() <= 1e-13 || !self.substituted[c],
                        "PARANOIA: {context} active row {i} still references substituted col {c} (a={a})"
                    );
                    if let Some(&x) = dbg.values.get(c) {
                        let term = a * x;
                        act += term;
                        max_term = max_term.max(term.abs());
                    }
                }
                if self.row_lhs[i].is_finite() {
                    let sc = 1.0_f64.max(self.row_lhs[i].abs()).max(max_term);
                    assert!(
                        act + dbg.tol * sc >= self.row_lhs[i],
                        "PARANOIA: {context} row {i} violated LHS: act={act} < lhs={}",
                        self.row_lhs[i]
                    );
                }
                if self.row_rhs[i].is_finite() {
                    let sc = 1.0_f64.max(self.row_rhs[i].abs()).max(max_term);
                    assert!(
                        act - dbg.tol * sc <= self.row_rhs[i],
                        "PARANOIA: {context} row {i} violated RHS: act={act} > rhs={}",
                        self.row_rhs[i]
                    );
                }
            }
            if let Some(orig_min) = self.orig_debug_min_obj
                && orig_min.is_finite()
            {
                let obj_sign = match self.problem.obj_sense {
                    ObjSense::Minimize => 1.0,
                    ObjSense::Maximize => -1.0,
                };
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
        {
            let _ = (self, context);
        }
    }

    /// Verifies a presolve-solved original solution against the debug witness objective.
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
        {
            let _ = (self, orig_vals);
        }
    }

    /// Finalizes the transformed debug witness for handoff to search, attaching its unmapped
    /// original-space solution so `DebugSolution::min_obj` works identically on `orig` and
    /// `ScaledSearchModels::scaled_orig`.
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
        {
            let _ = reduced;
        }
        Some(dbg.clone().with_orig_values(orig_vals))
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
        let Some(dbg) = self.debug_sol.as_mut() else {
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
        if piv_a.abs() <= 1e-13 {
            return;
        }
        let mut new_val = (bound - rest) / piv_a;
        if matches!(self.var_types[j], VarType::Binary | VarType::Integer)
            && (new_val - new_val.round()).abs() <= 1e-6
        {
            new_val = new_val.round();
        }
        if let Some(slot) = dbg.values.get_mut(j) {
            *slot = new_val;
        }
        #[cfg(feature = "paranoia")]
        assert_witness_var_domain(
            self.var_types[j],
            j,
            new_val,
            (self.lb[j], self.ub[j]),
            dbg.tol,
            context,
        );
        #[cfg(not(feature = "paranoia"))]
        let _ = context;
    }

    /// Updates a binary witness when binary `elim` is dominated by `dom` and fixed to `0`.
    pub(super) fn witness_dom_binary_zero(&mut self, dom: usize, elim: usize) {
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        if elim < dbg.values.len() && dom < dbg.values.len() {
            if dbg.values[elim] > 0.5 {
                dbg.values[elim] = 0.0;
                dbg.values[dom] = 1.0;
            } else {
                dbg.values[elim] = 0.0;
            }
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
        if elim < dbg.values.len() && dom < dbg.values.len() {
            let delta = dbg.values[elim] - target_elim;
            let mut new_dom = dbg.values[dom] + scale_elim_over_dom * delta;
            if matches!(self.var_types[dom], VarType::Binary | VarType::Integer)
                && (new_dom - new_dom.round()).abs() <= 1e-6
            {
                new_dom = new_dom.round();
            }
            dbg.values[dom] = new_dom;
            dbg.values[elim] = target_elim;
            #[cfg(feature = "paranoia")]
            assert_witness_var_domain(
                self.var_types[dom],
                dom,
                new_dom,
                (self.lb[dom], self.ub[dom]),
                dbg.tol,
                context,
            );
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = context;
    }

    /// Sets `x*[elim] = offset + sum (w_k * x*[k])` before marking `elim` substituted.
    pub(super) fn witness_linear_sub(
        &mut self,
        elim: usize,
        offset: f64,
        terms: &[(usize, f64)],
        context: &str,
    ) {
        let Some(dbg) = self.debug_sol.as_mut() else {
            return;
        };
        let mut new_val = offset;
        for &(k, w_k) in terms {
            if let Some(&x_k) = dbg.values.get(k) {
                new_val += w_k * x_k;
            }
        }
        if matches!(self.var_types[elim], VarType::Binary | VarType::Integer)
            && (new_val - new_val.round()).abs() <= 1e-6
        {
            new_val = new_val.round();
        }
        if let Some(slot) = dbg.values.get_mut(elim) {
            *slot = new_val;
        }
        #[cfg(feature = "paranoia")]
        assert_witness_var_domain(
            self.var_types[elim],
            elim,
            new_val,
            (self.lb[elim], self.ub[elim]),
            dbg.tol,
            context,
        );
        #[cfg(not(feature = "paranoia"))]
        let _ = context;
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
        if keep < dbg.values.len() && drop < dbg.values.len() {
            let mut merged = dbg.values[keep] + scale * dbg.values[drop];
            if is_int && (merged - merged.round()).abs() <= 1e-6 {
                merged = merged.round();
            }
            dbg.values[keep] = merged;
            dbg.values[drop] = 0.0;
            #[cfg(feature = "paranoia")]
            assert_witness_var_domain(
                self.var_types[keep],
                keep,
                merged,
                (self.lb[keep], self.ub[keep]),
                dbg.tol,
                context,
            );
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = context;
    }
}

#[cfg(all(test, feature = "paranoia"))]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::state::PresolveState;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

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
