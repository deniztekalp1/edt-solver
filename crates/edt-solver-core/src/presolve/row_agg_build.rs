//! Reduced-problem builder for exact interchangeable row aggregation.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::postsolve::{PostsolveOp, PresolveMap, RowAggKind, RowAggregationOp};
use crate::presolve::row_agg::RowAggStep;
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};

pub(super) struct CandidateGroup {
    pub kind: RowAggKind,
    pub rows: Vec<usize>,
    pub row_cols: Vec<Vec<usize>>,
}

impl CandidateGroup {
    pub(super) fn saved_cols(&self) -> usize {
        self.rows
            .len()
            .saturating_sub(1)
            .saturating_mul(self.row_cols[0].len())
    }
}

fn build_reduced_rows(
    problem: &MipProblem,
    row_is_rep: &[Option<(RowAggKind, usize)>],
    row_removed: &[bool],
    orig_to_reduced: &[Option<usize>],
    rows_removed: usize,
    budget: Budget,
) -> Option<Vec<ConstraintRow>> {
    let mut reduced_rows: Vec<ConstraintRow> =
        Vec::with_capacity(problem.num_rows() - rows_removed);
    for (r, row) in problem.rows.iter().enumerate() {
        if r.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if row_removed[r] {
            continue;
        }
        crate::work::add((row.cols.len() + 1) as u64);
        let (r_cols, r_vals): (Vec<ColIdx>, Vec<f64>) = row
            .cols
            .iter()
            .zip(row.vals.iter())
            .filter_map(|(&c, &a)| orig_to_reduced[c.as_usize()].map(|rc| (ColIdx(rc as u32), a)))
            .unzip();
        let (sense, lhs, rhs, vals) = match row_is_rep[r] {
            Some((RowAggKind::ExactlyOne, gm)) => {
                let gm_f = gm as f64;
                (RowSense::Eq, gm_f, gm_f, vec![1.0; r_cols.len()])
            }
            Some((RowAggKind::AtMostOne, gm)) => {
                let gm_f = gm as f64;
                (
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    gm_f,
                    vec![1.0; r_cols.len()],
                )
            }
            None => (row.sense, row.lhs, row.rhs, r_vals),
        };
        reduced_rows.push(ConstraintRow {
            name: row.name.clone(),
            sense,
            lhs,
            rhs,
            cols: r_cols,
            vals,
        });
    }
    Some(reduced_rows)
}

pub(super) fn rebuild_aggregated_problem(
    problem: &MipProblem,
    selected: &[CandidateGroup],
    budget: Budget,
) -> Option<RowAggStep> {
    let n = problem.num_vars();
    let m = problem.num_rows();
    let mut row_is_rep: Vec<Option<(RowAggKind, usize)>> = vec![None; m];
    let mut row_removed = vec![false; m];
    let mut col_is_rep: Vec<Option<usize>> = vec![None; n];
    let mut col_removed = vec![false; n];
    let mut rows_removed = 0usize;
    let mut cols_removed = 0usize;

    for grp in selected {
        let gm = grp.rows.len();
        let gq = grp.row_cols[0].len();
        row_is_rep[grp.rows[0]] = Some((grp.kind, gm));
        for &r in &grp.rows[1..] {
            row_removed[r] = true;
            rows_removed += 1;
        }
        for &c in &grp.row_cols[0] {
            col_is_rep[c] = Some(gm);
        }
        for r_cols in &grp.row_cols[1..] {
            for &c in r_cols {
                col_removed[c] = true;
            }
        }
        cols_removed += (gm - 1) * gq;
    }

    let mut orig_to_reduced: Vec<Option<usize>> = vec![None; n];
    let mut reduced_to_orig: Vec<usize> = Vec::with_capacity(n - cols_removed);
    let mut reduced_vars: Vec<Variable> = Vec::with_capacity(n - cols_removed);
    for (c, var) in problem.vars.iter().enumerate() {
        if col_removed[c] {
            continue;
        }
        let red_c = reduced_vars.len();
        orig_to_reduced[c] = Some(red_c);
        reduced_to_orig.push(c);
        let mut new_var = var.clone();
        if let Some(gm) = col_is_rep[c] {
            new_var.var_type = VarType::Integer;
            new_var.lb = 0.0;
            new_var.ub = gm as f64;
        }
        reduced_vars.push(new_var);
    }
    crate::work::add(n as u64);

    let reduced_rows = build_reduced_rows(
        problem,
        &row_is_rep,
        &row_removed,
        &orig_to_reduced,
        rows_removed,
        budget,
    )?;

    let mut postsolve_ops = Vec::with_capacity(selected.len());
    for grp in selected {
        let num_rows = grp.rows.len();
        let num_options = grp.row_cols[0].len();
        let mut row_option_cols = Vec::with_capacity(num_rows * num_options);
        for cols in &grp.row_cols {
            row_option_cols.extend_from_slice(cols);
        }
        postsolve_ops.push(PostsolveOp::RowAggregation(RowAggregationOp {
            kind: grp.kind,
            num_rows,
            num_options,
            row_option_cols,
        }));
    }

    if budget.is_time_exceeded() {
        return None;
    }

    let orig_nnz = i64::try_from(problem.num_nnz()).unwrap_or(i64::MAX);
    let reduced = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        reduced_vars,
        reduced_rows,
    );
    let red_nnz = i64::try_from(reduced.num_nnz()).unwrap_or(i64::MAX);
    let nnz_delta = red_nnz.saturating_sub(orig_nnz);
    let map = PresolveMap {
        orig_num_vars: n,
        reduced_to_orig,
        fixed_values: vec![None; n],
        postsolve_ops,
    };

    Some(RowAggStep {
        reduced,
        map,
        groups_merged: selected.len(),
        rows_removed,
        cols_removed,
        nnz_delta,
    })
}
