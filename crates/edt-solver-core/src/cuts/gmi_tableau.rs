//! Certified tableau-row extraction and reconstruction-residual bounding for GMI cuts.

use crate::cuts::pool::DenseAcc;
use crate::cuts::{GMI_FRAC_MAX, GMI_FRAC_MIN};
use crate::lp::lu::SparseVec;
use crate::lp::{Basis, LpProblem, VarStatus};

pub(super) struct TableauScratch {
    pub(super) alpha: DenseAcc,
    abs_nb: DenseAcc,
    nb_err: DenseAcc,
    basic: DenseAcc,
    abs_basic: DenseAcc,
}

impl TableauScratch {
    pub(super) fn new(n: usize, m: usize) -> Self {
        Self {
            alpha: DenseAcc::new(n + m),
            abs_nb: DenseAcc::new(n + m),
            nb_err: DenseAcc::new(n + m),
            basic: DenseAcc::new(m),
            abs_basic: DenseAcc::new(m),
        }
    }

    fn clear(&mut self) {
        self.alpha.clear();
        self.abs_nb.clear();
        self.nb_err.clear();
        self.basic.clear();
        self.abs_basic.clear();
    }

    #[inline]
    pub(super) fn unbounded_nb_err(
        &self,
        lp: &LpProblem,
        col_lb: &[f64],
        col_ub: &[f64],
        j: usize,
        max_basic_err: f64,
    ) -> f64 {
        let (lo, hi) = var_bounds(lp, col_lb, col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            return 0.0;
        }
        let err_j = self.nb_err.get(j);
        if err_j == 0.0 && max_basic_err == 0.0 {
            0.0
        } else if j < lp.num_cols {
            err_j + (4.0 * f64::EPSILON + max_basic_err) * self.abs_nb.get(j)
        } else {
            max_basic_err * self.abs_nb.get(j)
        }
    }
}

pub(super) struct TableauExtractSpec<'a> {
    pub(super) lp: &'a LpProblem,
    pub(super) basis: &'a Basis,
    pub(super) col_lb: &'a [f64],
    pub(super) col_ub: &'a [f64],
    pub(super) node_lb: &'a [f64],
    pub(super) node_ub: &'a [f64],
    pub(super) target_pos: usize,
    pub(super) target_primal: f64,
    pub(super) include_fixed_structural: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TableauRowCert {
    pub(super) f0: f64,
    pub(super) row_err: f64,
    pub(super) max_basic_err: f64,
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

fn add_nb_term(scratch: &mut TableauScratch, j: usize, contrib: f64, prod_err: f64) {
    let prev = scratch.alpha.get(j);
    let sum = prev + contrib;
    let v = sum - prev;
    let sum_err = ((prev - (sum - v)) + (contrib - v)).abs();
    scratch.alpha.add(j, contrib);
    scratch.abs_nb.add(j, contrib.abs());
    let tot_err = prod_err + sum_err;
    if tot_err != 0.0 {
        scratch.nb_err.add(j, tot_err);
    }
}

fn accumulate_rho_into_tableau(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<(f64, f64, f64)> {
    let lp = spec.lp;
    let basis = spec.basis;
    let n = lp.num_cols;
    let (mut fixed_err, mut b_bar, mut b_bar_abs) = (0.0_f64, 0.0_f64, 0.0_f64);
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
                let prod_err = rho_r.mul_add(a_rc, -contrib).abs();
                add_nb_term(scratch, c, contrib, prod_err);
            } else if status == VarStatus::FIXED {
                let width = (spec.col_ub[c] - spec.col_lb[c]).abs();
                let err = contrib.abs() * width;
                if !spec.col_lb[c].is_finite() || !spec.col_ub[c].is_finite() || err > 1e-12 {
                    return None;
                }
                fixed_err += err;
                let term = -contrib * spec.node_lb[c];
                b_bar += term;
                b_bar_abs += term.abs();
            }
        }
        let logical = n + r;
        let lstatus = basis.var_status[logical];
        if let Some(q) = lstatus.basic_pos() {
            scratch.basic.add(q, -rho_r);
            scratch.abs_basic.add(q, rho_r.abs());
        } else if lstatus.is_nb_active() {
            add_nb_term(scratch, logical, -rho_r, 0.0);
        } else if lstatus == VarStatus::FIXED {
            let width = (lp.row_rhs[r] - lp.row_lhs[r]).abs();
            let err = rho_r.abs() * width;
            if !lp.row_lhs[r].is_finite() || !lp.row_rhs[r].is_finite() || err > 1e-12 {
                return None;
            }
            fixed_err += err;
            let term = rho_r * lp.row_rhs[r];
            b_bar += term;
            b_bar_abs += term.abs();
        }
    }
    (fixed_err.is_finite() && b_bar.is_finite() && b_bar_abs.is_finite())
        .then_some((fixed_err, b_bar, b_bar_abs))
}

fn nonbasic_active_bound(spec: &TableauExtractSpec<'_>, j: usize) -> Option<f64> {
    let lp = spec.lp;
    match spec.basis.var_status[j] {
        VarStatus::AT_LOWER | VarStatus::FIXED => {
            let b = if j < lp.num_cols {
                spec.node_lb[j]
            } else {
                lp.row_lhs[j - lp.num_cols]
            };
            b.is_finite().then_some(b)
        }
        VarStatus::AT_UPPER => {
            let b = if j < lp.num_cols {
                spec.node_ub[j]
            } else {
                lp.row_rhs[j - lp.num_cols]
            };
            b.is_finite().then_some(b)
        }
        VarStatus::ZERO => Some(0.0),
        _ => None,
    }
}

/// Extracts `alpha = rho^T [A | -I]` on nonbasic variables while certifying `rho^T B = e_p^T`,
/// verifying the exact tableau RHS `b_bar` against `target_primal`, and bounding reconstruction error.
pub(super) fn extract_tableau_row(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<TableauRowCert> {
    scratch.clear();
    let (mut row_err, mut b_bar, mut b_bar_abs) = accumulate_rho_into_tableau(spec, rho, scratch)?;

    let basis = spec.basis;
    let p = spec.target_pos;
    let err_p = (scratch.basic.get(p) - 1.0).abs();
    let abs_p = scratch.abs_basic.get(p).max(1.0);
    let mut max_basic_err = err_p;
    row_err += bounded_basic_var_err(spec, basis.basic_vars[p], err_p, abs_p)?;
    for &q in &scratch.basic.idx {
        if q == p {
            continue;
        }
        let err_q = scratch.basic.vals[q].abs();
        max_basic_err = max_basic_err.max(err_q);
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
        } else if (a == 0.0 && abs_j > 0.0) || abs_j > 1e4 * a.abs().max(1e-9) {
            return None;
        }
        let b_j = nonbasic_active_bound(spec, j)?;
        let term = -a * b_j;
        if !term.is_finite() {
            return None;
        }
        b_bar += term;
        b_bar_abs += term.abs();
    }

    let rhs_diff = (b_bar - spec.target_primal).abs();
    if !b_bar.is_finite() || !b_bar_abs.is_finite() || rhs_diff > 1e-6 {
        return None;
    }
    let f0 = b_bar - b_bar.floor();
    if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
        return None;
    }
    row_err += 4.0 * f64::EPSILON * b_bar_abs;
    row_err.is_finite().then_some(TableauRowCert {
        f0,
        row_err,
        max_basic_err,
    })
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
            node_lb: &lp_bdd.col_lb,
            node_ub: &lp_bdd.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        let cert_bdd = extract_tableau_row(&spec_bdd, &bad_rho, &mut scratch);
        assert!(
            cert_bdd.is_none_or(|c| c.row_err / c.f0.min(1.0 - c.f0) > 1e-4),
            "bounded basic residual must exceed GMI threshold, got {cert_bdd:?}"
        );

        let lp_unbdd = build_two_row_lp(f64::INFINITY, f64::INFINITY);
        let spec_unbdd = TableauExtractSpec {
            lp: &lp_unbdd,
            basis: &basis,
            col_lb: &lp_unbdd.col_lb,
            col_ub: &lp_unbdd.col_ub,
            node_lb: &lp_unbdd.col_lb,
            node_ub: &lp_unbdd.col_ub,
            target_pos: 0,
            target_primal: 0.5,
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
            node_lb: &lp.col_lb,
            node_ub: &lp.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        let cert = extract_tableau_row(&spec_bdd, &rho, &mut scratch);
        assert!(
            cert.is_none_or(|c| c.row_err / c.f0.min(1.0 - c.f0) > 1e-4),
            "bounded nonbasic cancellation on 1e6 * 1e12 must exceed GMI threshold, got {cert:?}"
        );

        lp.col_ub[2] = f64::INFINITY;
        let spec_unbdd = TableauExtractSpec {
            lp: &lp,
            basis: &basis,
            col_lb: &lp.col_lb,
            col_ub: &lp.col_ub,
            node_lb: &lp.col_lb,
            node_ub: &lp.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        assert!(
            extract_tableau_row(&spec_unbdd, &rho, &mut scratch).is_none(),
            "unbounded nonbasic catastrophic cancellation must be rejected"
        );
    }
}
