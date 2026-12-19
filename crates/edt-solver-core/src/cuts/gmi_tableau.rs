//! Certified tableau-row extraction and reconstruction-residual bounding for GMI cuts.

use crate::cuts::pool::DenseAcc;
use crate::lp::lu::SparseVec;
use crate::lp::{Basis, LpProblem, VarStatus};

pub(super) struct TableauScratch {
    pub(super) alpha: DenseAcc,
    abs_nb: DenseAcc,
    basic: DenseAcc,
    abs_basic: DenseAcc,
}

impl TableauScratch {
    pub(super) fn new(n: usize, m: usize) -> Self {
        Self {
            alpha: DenseAcc::new(n + m),
            abs_nb: DenseAcc::new(n + m),
            basic: DenseAcc::new(m),
            abs_basic: DenseAcc::new(m),
        }
    }

    fn clear(&mut self) {
        self.alpha.clear();
        self.abs_nb.clear();
        self.basic.clear();
        self.abs_basic.clear();
    }
}

pub(super) struct TableauExtractSpec<'a> {
    pub(super) lp: &'a LpProblem,
    pub(super) basis: &'a Basis,
    pub(super) col_lb: &'a [f64],
    pub(super) col_ub: &'a [f64],
    pub(super) target_pos: usize,
    pub(super) include_fixed_structural: bool,
}

fn var_bounds(lp: &LpProblem, col_lb: &[f64], col_ub: &[f64], j: usize) -> (f64, f64) {
    if j < lp.num_cols {
        (col_lb[j], col_ub[j])
    } else {
        let r = j - lp.num_cols;
        (lp.row_lhs[r], lp.row_rhs[r])
    }
}

fn bounded_basic_var_err(
    spec: &TableauExtractSpec<'_>,
    v: usize,
    err: f64,
    abs_sum: f64,
) -> Option<f64> {
    if !err.is_finite() || !abs_sum.is_finite() || err > 1e-9 {
        return None;
    }
    let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, v);
    if lo.is_finite() && hi.is_finite() {
        let tot = (err + 4.0 * f64::EPSILON * abs_sum) * (hi - lo).max(0.0);
        tot.is_finite().then_some(tot)
    } else if err <= 1e-12 && err <= 16.0 * f64::EPSILON * abs_sum && abs_sum <= 1e4 {
        Some(0.0)
    } else {
        None
    }
}

fn accumulate_rho_into_tableau(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<f64> {
    let lp = spec.lp;
    let basis = spec.basis;
    let n = lp.num_cols;
    let mut fixed_err = 0.0_f64;
    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if !rho_r.is_finite() || rho_r.abs() > 1e8 {
            return None;
        }
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let a_rc = lp.row_vals[pos];
            let contrib = rho_r * a_rc;
            if !contrib.is_finite() {
                return None;
            }
            if (!spec.col_lb[c].is_finite() || !spec.col_ub[c].is_finite())
                && (a_rc.abs() > 1e8 || (rho_r != 0.0 && rho_r.abs() < 1e-8))
            {
                return None;
            }
            let status = basis.var_status[c];
            if let Some(q) = status.basic_pos() {
                scratch.basic.add(q, contrib);
                scratch.abs_basic.add(q, contrib.abs());
            } else if spec.include_fixed_structural || status.is_nb_active() {
                scratch.alpha.add(c, contrib);
                scratch.abs_nb.add(c, contrib.abs());
            } else if status == VarStatus::FIXED {
                let width = (spec.col_ub[c] - spec.col_lb[c]).abs();
                let err = contrib.abs() * width;
                if !spec.col_lb[c].is_finite() || !spec.col_ub[c].is_finite() || err > 1e-12 {
                    return None;
                }
                fixed_err += err;
            }
        }
        let logical = n + r;
        let lstatus = basis.var_status[logical];
        if let Some(q) = lstatus.basic_pos() {
            scratch.basic.add(q, -rho_r);
            scratch.abs_basic.add(q, rho_r.abs());
        } else if lstatus.is_nb_active() {
            scratch.alpha.add(logical, -rho_r);
            scratch.abs_nb.add(logical, rho_r.abs());
        } else if lstatus == VarStatus::FIXED {
            let width = (lp.row_rhs[r] - lp.row_lhs[r]).abs();
            let err = rho_r.abs() * width;
            if !lp.row_lhs[r].is_finite() || !lp.row_rhs[r].is_finite() || err > 1e-12 {
                return None;
            }
            fixed_err += err;
        }
    }
    fixed_err.is_finite().then_some(fixed_err)
}

/// Extracts `alpha = rho^T [A | -I]` on nonbasic variables while certifying `rho^T B = e_p^T`
/// and bounding domain-weighted reconstruction and cancellation error.
pub(super) fn extract_tableau_row(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<f64> {
    scratch.clear();
    let mut row_err = accumulate_rho_into_tableau(spec, rho, scratch)?;

    let basis = spec.basis;
    let p = spec.target_pos;
    let err_p = (scratch.basic.get(p) - 1.0).abs();
    let abs_p = scratch.abs_basic.get(p).max(1.0);
    row_err += bounded_basic_var_err(spec, basis.basic_vars[p], err_p, abs_p)?;
    for &q in &scratch.basic.idx {
        if q == p {
            continue;
        }
        let err_q = scratch.basic.vals[q].abs();
        row_err +=
            bounded_basic_var_err(spec, basis.basic_vars[q], err_q, scratch.abs_basic.vals[q])?;
    }

    for &j in &scratch.alpha.idx {
        let a = scratch.alpha.vals[j];
        if !a.is_finite() || a.abs() > 1e7 || (basis.var_status[j] == VarStatus::ZERO && a != 0.0) {
            return None;
        }
        let abs_j = scratch.abs_nb.vals[j];
        let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            row_err += 4.0 * f64::EPSILON * abs_j * (hi - lo).max(0.0);
        } else if abs_j > 1e4 * a.abs().max(1e-9) {
            return None;
        }
    }
    row_err.is_finite().then_some(row_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn build_two_row_lp(w_ub: f64, z_ub: f64) -> LpProblem {
        let prob = MipProblem::new(
            "resid_cert".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "y".into(),
                    obj: 1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "w".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: w_ub,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "z".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: z_ub,
                    var_type: VarType::Integer,
                },
            ],
            vec![
                ConstraintRow {
                    name: "bal".into(),
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1_048_576.0, 524_288.0, 0.000_976_562_5],
                    sense: RowSense::Eq,
                    lhs: 524_288.000_976_562_5,
                    rhs: 524_288.000_976_562_5,
                },
                ConstraintRow {
                    name: "link".into(),
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![2_097_152.0, -2_097_152.0],
                    sense: RowSense::Eq,
                    lhs: 2_097_152.0,
                    rhs: 2_097_152.0,
                },
            ],
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn corrupted_rho_with_basic_residual_caught_for_bounded_and_unbounded() {
        let basis = Basis {
            basic_vars: vec![0, 2],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::AT_LOWER,
                VarStatus::basic(1),
                VarStatus::AT_LOWER,
                VarStatus::FIXED,
                VarStatus::FIXED,
            ],
            dse_weights: None,
        };
        let mut bad_rho = SparseVec::default();
        bad_rho.push(0, 1.0 / 1_048_576.0);

        let lp_bdd = build_two_row_lp(536_870_914.0, 536_870_912.0);
        let mut scratch = TableauScratch::new(lp_bdd.num_cols, lp_bdd.num_rows);
        let spec_bdd = TableauExtractSpec {
            lp: &lp_bdd,
            basis: &basis,
            col_lb: &lp_bdd.col_lb,
            col_ub: &lp_bdd.col_ub,
            target_pos: 0,
            include_fixed_structural: true,
        };
        let err_bdd = extract_tableau_row(&spec_bdd, &bad_rho, &mut scratch);
        assert!(
            err_bdd.is_none_or(|e| e / 0.5 > 1e-4),
            "bounded basic residual must exceed GMI threshold, got {err_bdd:?}"
        );

        let lp_unbdd = build_two_row_lp(f64::INFINITY, f64::INFINITY);
        let spec_unbdd = TableauExtractSpec {
            lp: &lp_unbdd,
            basis: &basis,
            col_lb: &lp_unbdd.col_lb,
            col_ub: &lp_unbdd.col_ub,
            target_pos: 0,
            include_fixed_structural: true,
        };
        assert!(
            extract_tableau_row(&spec_unbdd, &bad_rho, &mut scratch).is_none(),
            "unbounded basic residual must be rejected"
        );
    }

    #[test]
    fn nonbasic_catastrophic_cancellation_flagged_or_rejected() {
        let prob = MipProblem::new(
            "cancel_nb".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "w".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "z".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: 1e12,
                    var_type: VarType::Integer,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1e6],
                    sense: RowSense::Eq,
                    lhs: 1.5,
                    rhs: 1.5,
                },
                ConstraintRow {
                    name: "r1".into(),
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1e6],
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                },
            ],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let basis = Basis {
            basic_vars: vec![0, 1],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::basic(1),
                VarStatus::AT_LOWER,
                VarStatus::FIXED,
                VarStatus::FIXED,
            ],
            dse_weights: None,
        };
        let mut rho = SparseVec::default();
        rho.push(0, 1.0);
        rho.push(1, -1.0);
        let mut scratch = TableauScratch::new(lp.num_cols, lp.num_rows);
        let spec_bdd = TableauExtractSpec {
            lp: &lp,
            basis: &basis,
            col_lb: &lp.col_lb,
            col_ub: &lp.col_ub,
            target_pos: 0,
            include_fixed_structural: true,
        };
        let err = extract_tableau_row(&spec_bdd, &rho, &mut scratch);
        assert!(
            err.is_none_or(|e| e / 0.5 > 1e-4),
            "bounded nonbasic cancellation on 1e6 * 1e12 must exceed GMI threshold, got {err:?}"
        );

        lp.col_ub[2] = f64::INFINITY;
        let spec_unbdd = TableauExtractSpec {
            lp: &lp,
            basis: &basis,
            col_lb: &lp.col_lb,
            col_ub: &lp.col_ub,
            target_pos: 0,
            include_fixed_structural: true,
        };
        assert!(
            extract_tableau_row(&spec_unbdd, &rho, &mut scratch).is_none(),
            "unbounded nonbasic catastrophic cancellation must be rejected"
        );
    }
}
