//! Certified tableau-row extraction and reconstruction-residual bounding for GMI cuts.

use crate::cuts::pool::DenseAcc;
use crate::cuts::{GMI_FRAC_MAX, GMI_FRAC_MIN};
use crate::lp::lu::SparseVec;
use crate::lp::{Basis, LpProblem, VarStatus};

pub(super) fn gmi_gamma(a_bar: f64, f0: f64, y_is_int: bool) -> f64 {
    if y_is_int {
        let dist_to_int = a_bar - a_bar.round();
        if dist_to_int == 0.0 {
            0.0
        } else if dist_to_int > 0.0 {
            if dist_to_int <= f0 {
                dist_to_int / f0
            } else {
                (1.0 - dist_to_int) / (1.0 - f0)
            }
        } else {
            let one_minus_fj = -dist_to_int;
            let fj = 1.0 - one_minus_fj;
            if fj <= f0 {
                fj / f0
            } else {
                one_minus_fj / (1.0 - f0)
            }
        }
    } else if a_bar >= 0.0 {
        a_bar / f0
    } else {
        -a_bar / (1.0 - f0)
    }
}

pub(super) struct TableauScratch {
    pub(super) alpha: DenseAcc,
    abs_nb: DenseAcc,
    nb_err: DenseAcc,
    basic: DenseAcc,
    abs_basic: DenseAcc,
    basic_err: DenseAcc,
}

impl TableauScratch {
    pub(super) fn new(n: usize, m: usize) -> Self {
        Self {
            alpha: DenseAcc::new(n + m),
            abs_nb: DenseAcc::new(n + m),
            nb_err: DenseAcc::new(n + m),
            basic: DenseAcc::new(m),
            abs_basic: DenseAcc::new(m),
            basic_err: DenseAcc::new(m),
        }
    }

    fn clear(&mut self) {
        self.alpha.clear();
        self.abs_nb.clear();
        self.nb_err.clear();
        self.basic.clear();
        self.abs_basic.clear();
        self.basic_err.clear();
    }

    #[inline]
    pub(super) fn unbounded_nb_err(
        &self,
        lp: &LpProblem,
        col_lb: &[f64],
        col_ub: &[f64],
        j: usize,
    ) -> f64 {
        let (lo, hi) = var_bounds(lp, col_lb, col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            0.0
        } else {
            2.0 * self.nb_err.get(j)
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
}

#[derive(Default)]
struct RhsAcc {
    val: f64,
    err: f64,
}

impl RhsAcc {
    fn add_prod(&mut self, a: f64, b: f64) -> bool {
        let Some((prod, prod_err)) = exact_prod(a, b) else {
            return false;
        };
        let Some((sum, sum_err)) = exact_sum(self.val, prod) else {
            return false;
        };
        self.val = sum;
        self.err += prod_err + sum_err;
        self.err.is_finite()
    }
}

#[inline]
fn exact_prod(a: f64, b: f64) -> Option<(f64, f64)> {
    let prod = a * b;
    if !prod.is_finite() {
        return None;
    }
    if a != 0.0 && b != 0.0 && prod.abs() < 1e-290 {
        return None;
    }
    let prod_err = a.mul_add(b, -prod).abs();
    prod_err.is_finite().then_some((prod, prod_err))
}

#[inline]
fn exact_sum(prev: f64, term: f64) -> Option<(f64, f64)> {
    let sum = prev + term;
    if !sum.is_finite() {
        return None;
    }
    let v = sum - prev;
    let sum_err = ((prev - (sum - v)) + (term - v)).abs();
    sum_err.is_finite().then_some((sum, sum_err))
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
    basic_err: f64,
    abs_sum: f64,
) -> Option<f64> {
    let delta = err + 2.0 * basic_err;
    if !delta.is_finite() || !abs_sum.is_finite() || delta > 1e-9 {
        return None;
    }
    let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, v);
    if lo.is_finite() && hi.is_finite() {
        let scale = lo.abs().max(hi.abs());
        let tot = delta * scale;
        tot.is_finite().then_some(tot)
    } else if delta == 0.0 && abs_sum <= 1e4 {
        Some(0.0)
    } else {
        None
    }
}

fn add_acc_term(
    acc: &mut DenseAcc,
    abs_acc: &mut DenseAcc,
    err_acc: &mut DenseAcc,
    j: usize,
    contrib: f64,
    prod_err: f64,
) -> bool {
    let prev = acc.get(j);
    let Some((_, sum_err)) = exact_sum(prev, contrib) else {
        return false;
    };
    acc.add(j, contrib);
    abs_acc.add(j, contrib.abs());
    let tot_err = prod_err + sum_err;
    if tot_err != 0.0 {
        err_acc.add(j, tot_err);
    }
    true
}

fn accumulate_rho_row_cols(
    spec: &TableauExtractSpec<'_>,
    r: usize,
    rho_r: f64,
    scratch: &mut TableauScratch,
    fixed_err: &mut f64,
    b_bar: &mut RhsAcc,
) -> bool {
    let lp = spec.lp;
    let basis = spec.basis;
    let tiny_rho = rho_r.abs() < 1e-8;
    for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
        let c = lp.row_cols[pos];
        let a_rc = lp.row_vals[pos];
        if a_rc == 0.0 {
            continue;
        }
        let Some((contrib, prod_err)) = exact_prod(rho_r, a_rc) else {
            return false;
        };
        if (!spec.col_lb[c].is_finite() || !spec.col_ub[c].is_finite())
            && (a_rc.abs() > 1e8 || tiny_rho)
        {
            return false;
        }
        let status = basis.var_status[c];
        if let Some(q) = status.basic_pos() {
            if !add_acc_term(
                &mut scratch.basic,
                &mut scratch.abs_basic,
                &mut scratch.basic_err,
                q,
                contrib,
                prod_err,
            ) {
                return false;
            }
        } else if spec.include_fixed_structural || status.is_nb_active() {
            if !add_acc_term(
                &mut scratch.alpha,
                &mut scratch.abs_nb,
                &mut scratch.nb_err,
                c,
                contrib,
                prod_err,
            ) {
                return false;
            }
        } else if status == VarStatus::FIXED {
            let width = (spec.col_ub[c] - spec.col_lb[c]).abs();
            let scale = spec.col_lb[c].abs().max(spec.col_ub[c].abs());
            let err = contrib.abs() * width + 2.0 * prod_err * scale;
            if !spec.col_lb[c].is_finite() || !spec.col_ub[c].is_finite() || err > 1e-12 {
                return false;
            }
            *fixed_err += err;
            if !b_bar.add_prod(-contrib, spec.col_lb[c]) {
                return false;
            }
        }
    }
    true
}

fn accumulate_rho_into_tableau(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<(f64, RhsAcc)> {
    let lp = spec.lp;
    let basis = spec.basis;
    let n = lp.num_cols;
    let mut fixed_err = 0.0_f64;
    let mut b_bar = RhsAcc::default();
    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if rho_r == 0.0 {
            continue;
        }
        if !rho_r.is_finite() || rho_r.abs() > 1e8 {
            return None;
        }
        let logical = n + r;
        let lstatus = basis.var_status[logical];
        if let Some(q) = lstatus.basic_pos()
            && q != spec.target_pos
        {
            if rho_r.abs() > 1e-9 {
                return None;
            }
            continue;
        }
        if !accumulate_rho_row_cols(spec, r, rho_r, scratch, &mut fixed_err, &mut b_bar) {
            return None;
        }
        if let Some(q) = lstatus.basic_pos() {
            if !add_acc_term(
                &mut scratch.basic,
                &mut scratch.abs_basic,
                &mut scratch.basic_err,
                q,
                -rho_r,
                0.0,
            ) {
                return None;
            }
        } else if lstatus.is_nb_active() {
            if !add_acc_term(
                &mut scratch.alpha,
                &mut scratch.abs_nb,
                &mut scratch.nb_err,
                logical,
                -rho_r,
                0.0,
            ) {
                return None;
            }
        } else if lstatus == VarStatus::FIXED {
            let width = (lp.row_rhs[r] - lp.row_lhs[r]).abs();
            let err = rho_r.abs() * width;
            if !lp.row_lhs[r].is_finite() || !lp.row_rhs[r].is_finite() || err > 1e-12 {
                return None;
            }
            fixed_err += err;
            if !b_bar.add_prod(rho_r, lp.row_rhs[r]) {
                return None;
            }
        }
    }
    fixed_err.is_finite().then_some((fixed_err, b_bar))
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

pub(super) fn extract_tableau_row(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<TableauRowCert> {
    scratch.clear();
    let (mut row_err, mut b_bar) = accumulate_rho_into_tableau(spec, rho, scratch)?;

    let basis = spec.basis;
    let p = spec.target_pos;
    let err_p = (scratch.basic.get(p) - 1.0).abs();
    let abs_p = scratch.abs_basic.get(p).max(1.0);
    row_err += bounded_basic_var_err(
        spec,
        basis.basic_vars[p],
        err_p,
        scratch.basic_err.get(p),
        abs_p,
    )?;
    for &q in &scratch.basic.idx {
        if q == p {
            continue;
        }
        let err_q = scratch.basic.vals[q].abs();
        row_err += bounded_basic_var_err(
            spec,
            basis.basic_vars[q],
            err_q,
            scratch.basic_err.get(q),
            scratch.abs_basic.vals[q],
        )?;
    }

    for &j in &scratch.alpha.idx {
        let a = scratch.alpha.vals[j];
        if !a.is_finite() || a.abs() > 1e7 || (basis.var_status[j] == VarStatus::ZERO && a != 0.0) {
            return None;
        }
        let abs_j = scratch.abs_nb.vals[j];
        let nb_err_j = 2.0 * scratch.nb_err.get(j);
        let b_j = nonbasic_active_bound(spec, j)?;
        let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            let scale = lo.abs().max(hi.abs()).max(b_j.abs());
            row_err += nb_err_j * scale;
        } else {
            if (a == 0.0 && abs_j > 0.0) || abs_j > 1e4 * a.abs().max(1e-9) {
                return None;
            }
            row_err += nb_err_j * b_j.abs();
        }
        if !b_bar.add_prod(-a, b_j) {
            return None;
        }
    }

    let rhs_diff = (b_bar.val - spec.target_primal).abs();
    if !b_bar.val.is_finite() || !b_bar.err.is_finite() || rhs_diff > 1e-6 {
        return None;
    }
    let f0 = b_bar.val - b_bar.val.floor();
    if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
        return None;
    }
    row_err = (row_err + 2.0 * b_bar.err) * (1.0 + 1e-6);
    row_err
        .is_finite()
        .then_some(TableauRowCert { f0, row_err })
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
                    vals: vec![3.0, 3.0, 3e6],
                    sense: RowSense::Eq,
                    lhs: 4.5,
                    rhs: 4.5,
                },
                ConstraintRow {
                    name: "r1".into(),
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![3.0, 3e6],
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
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
        rho.push(0, 1.0 / 3.0);
        rho.push(1, -1.0 / 3.0);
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
