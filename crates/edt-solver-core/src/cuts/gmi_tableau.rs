//! Certified tableau-row extraction and reconstruction-residual bounding for GMI cuts.

use crate::cuts::pool::DenseAcc;
use crate::cuts::{GMI_FRAC_MAX, GMI_FRAC_MIN};
use crate::lp::lu::SparseVec;
use crate::lp::{Basis, LpProblem, VarStatus};

const MAX_UNBDD_BASIC_DELTA: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
pub(super) struct UnbddBasicTerm {
    pub(super) col: usize,
    pub(super) is_lower: bool,
    pub(super) bound: f64,
    pub(super) delta: f64,
}

pub(super) struct TableauScratch {
    pub(super) alpha: DenseAcc,
    abs_nb: DenseAcc,
    nb_err: DenseAcc,
    basic: DenseAcc,
    abs_basic: DenseAcc,
    basic_err: DenseAcc,
    pub(super) unbdd_basic: Vec<UnbddBasicTerm>,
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
            unbdd_basic: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.alpha.clear();
        self.abs_nb.clear();
        self.nb_err.clear();
        self.basic.clear();
        self.abs_basic.clear();
        self.basic_err.clear();
        self.unbdd_basic.clear();
    }

    #[inline]
    pub(super) fn unbounded_nb_err(
        &self,
        lp: &LpProblem,
        col_lb: &[f64],
        col_ub: &[f64],
        j: usize,
        target_scale_rel: f64,
    ) -> f64 {
        let (lo, hi) = var_bounds(lp, col_lb, col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            0.0
        } else {
            let base = 2.0 * self.nb_err.get(j) + self.alpha.vals[j].abs() * target_scale_rel;
            base * (1.0 + 2.0 * target_scale_rel)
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
    pub(super) target_scale_rel: f64,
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
    let basic_err_p = scratch.basic_err.get(p);
    let abs_p = scratch.abs_basic.get(p).max(1.0);
    let target_scale_rel = if let Some(e_p) =
        bounded_basic_var_err(spec, basis.basic_vars[p], err_p, basic_err_p, abs_p)
    {
        row_err += e_p;
        0.0
    } else {
        let delta_p = err_p + 2.0 * basic_err_p;
        if !delta_p.is_finite() || delta_p > MAX_UNBDD_BASIC_DELTA || abs_p > 1e4 {
            return None;
        }
        delta_p / (1.0 - delta_p)
    };
    let scale_mult = 1.0 + 2.0 * target_scale_rel;
    row_err *= scale_mult;

    for &q in &scratch.basic.idx {
        if q == p {
            continue;
        }
        let v_q = basis.basic_vars[q];
        let err_q = scratch.basic.vals[q].abs() * scale_mult;
        let basic_err_q = scratch.basic_err.get(q) * scale_mult;
        let abs_q = scratch.abs_basic.vals[q];
        if let Some(e_q) = bounded_basic_var_err(spec, v_q, err_q, basic_err_q, abs_q) {
            row_err += e_q;
            continue;
        }
        let delta_q = err_q + 2.0 * basic_err_q;
        let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, v_q);
        if v_q >= spec.lp.num_cols
            || (!lo.is_finite() && !hi.is_finite())
            || !delta_q.is_finite()
            || delta_q > MAX_UNBDD_BASIC_DELTA
            || abs_q > 1e4
        {
            return None;
        }
        let (is_lower, bound) = if lo.is_finite() {
            (true, lo)
        } else {
            (false, hi)
        };
        row_err += delta_q * bound.abs();
        scratch.unbdd_basic.push(UnbddBasicTerm {
            col: v_q,
            is_lower,
            bound,
            delta: delta_q,
        });
    }

    for &j in &scratch.alpha.idx {
        let a = scratch.alpha.vals[j];
        if !a.is_finite() || a.abs() > 1e7 || (basis.var_status[j] == VarStatus::ZERO && a != 0.0) {
            return None;
        }
        let abs_j = scratch.abs_nb.vals[j];
        let nb_err_j = (2.0 * scratch.nb_err.get(j) + a.abs() * target_scale_rel) * scale_mult;
        let b_j = nonbasic_active_bound(spec, j)?;
        let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            let max_span = (hi - b_j).abs().max((b_j - lo).abs());
            let scale = lo.abs().max(hi.abs()).max(b_j.abs()).max(max_span);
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
    row_err = (row_err + 2.0 * b_bar.err + (b_bar.val.abs() + b_bar.err) * target_scale_rel)
        * (1.0 + 1e-6);
    row_err.is_finite().then_some(TableauRowCert {
        f0,
        row_err,
        target_scale_rel,
    })
}

pub(super) fn apply_unbdd_basic_terms(
    scratch: &TableauScratch,
    f0: f64,
    max_cut_nnz: usize,
    cut_acc: &mut DenseAcc,
    cut_rhs: &mut f64,
) -> bool {
    if scratch.unbdd_basic.is_empty() {
        return true;
    }
    let max_abs = cut_acc
        .idx
        .iter()
        .map(|&c| cut_acc.vals[c].abs())
        .fold(0.0_f64, f64::max);
    if max_abs <= 1e-12 || !max_abs.is_finite() {
        return false;
    }
    let safe_floor =
        (4.0 * max_abs / crate::cuts::MAX_DYN_RANGE).max(2.0 * crate::cuts::DROP_COEFF_TOL);
    let inv_f = 1.0 / f0.min(1.0 - f0);
    for &term in &scratch.unbdd_basic {
        let min_gamma = (term.delta * inv_f) * (1.0 + 1e-6);
        if !min_gamma.is_finite() || min_gamma >= 1e-4 {
            return false;
        }
        let cur = cut_acc.get(term.col);
        let padded_gamma = min_gamma + 16.0 * f64::EPSILON * cur.abs();
        let (delta_coeff, rhs_delta) = if term.is_lower {
            let mut target = (cur - padded_gamma).next_down();
            if target.abs() < safe_floor {
                target = -safe_floor;
            }
            let gamma = cur - target;
            if !gamma.is_finite() || gamma < padded_gamma {
                return false;
            }
            (-gamma, -gamma * term.bound)
        } else {
            let mut target = (cur + padded_gamma).next_up();
            if target.abs() < safe_floor {
                target = safe_floor;
            }
            let gamma = target - cur;
            if !gamma.is_finite() || gamma < padded_gamma {
                return false;
            }
            (gamma, gamma * term.bound)
        };
        if !rhs_delta.is_finite() {
            return false;
        }
        cut_acc.add(term.col, delta_coeff);
        *cut_rhs += rhs_delta + 4.0 * f64::EPSILON * (cut_rhs.abs() + rhs_delta.abs());
        if cut_acc.idx.len() > max_cut_nnz * 2 {
            return false;
        }
    }
    true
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

    fn half_bdd_gmi_lp() -> LpProblem {
        let mk_var = |name: &str, obj: f64, ub: f64, vt: VarType| Variable {
            name: name.into(),
            obj,
            lb: 0.0,
            ub,
            var_type: vt,
        };
        let prob = MipProblem::new(
            "half_bdd_gmi".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", 1.0, f64::INFINITY, VarType::Integer),
                mk_var("x1", 0.0, f64::INFINITY, VarType::Integer),
                mk_var("y", 10.0, 1.0, VarType::Binary),
                mk_var("z", 0.1, f64::INFINITY, VarType::Continuous),
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![3.0, -3.0, 1.0, -1.0],
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                },
                ConstraintRow {
                    name: "r1".into(),
                    cols: vec![ColIdx(1), ColIdx(3)],
                    vals: vec![6.0, -1.0],
                    sense: RowSense::Eq,
                    lhs: 6.0,
                    rhs: 6.0,
                },
            ],
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn half_bounded_basic_rounding_emits_sound_gmi_cut_valid_at_large_values() {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::cuts::pool::CutContext;
        use crate::lp::{LpConfig, LpStatus, solve_lp};

        let lp = half_bdd_gmi_lp();
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.primal[0] - 4.0 / 3.0).abs() < 1e-9);
        assert!((sol.primal[1] - 1.0).abs() < 1e-9);

        let is_int = [true, true, true, false];
        let is_bin = [false, false, true, false];
        let row_int = [false, false];
        let vubs = [None; 4];
        let ctx = CutContext {
            lp: &lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_int,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let mut cuts = Vec::new();
        separate_gmi_cuts(&ctx, &sol.basis, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected valid GMI cut from half-bounded basic integer x0 with 1/3, 1/6 multipliers"
        );

        let eval = |cut: &crate::cuts::Cut, pt: &[f64]| -> f64 {
            cut.cols
                .iter()
                .zip(cut.vals.iter())
                .map(|(&c, &v)| v * pt[c])
                .sum()
        };
        let feas_pts = [
            [1.0_f64, 1.0, 1.0, 0.0],
            [4.0, 2.0, 1.0, 6.0],
            [2_999_999_998.0, 1_000_000_000.0, 1.0, 5_999_999_994.0],
        ];
        for cut in &cuts {
            assert!(
                eval(cut, &sol.primal) > cut.rhs + 1e-4,
                "GMI cut not violated at LP opt"
            );
            for pt in &feas_pts {
                assert!(
                    eval(cut, pt) <= cut.rhs + 1e-6 * (1.0 + cut.rhs.abs()),
                    "GMI cut cut off feasible point {pt:?}: lhs={} rhs={}",
                    eval(cut, pt),
                    cut.rhs
                );
            }
        }
    }

    #[test]
    fn opposite_sign_bounded_nonbasic_uses_full_span_under_target_scale_rel() {
        let bound = 1_000_000.0_f64;
        let prob = MipProblem::new(
            "opp_sign_nb".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    obj: 1.0,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "y".into(),
                    obj: 0.0,
                    lb: -bound,
                    ub: bound,
                    var_type: VarType::Continuous,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![3.0, 3.0],
                sense: RowSense::Eq,
                lhs: 1.5 - 3.0 * bound,
                rhs: 1.5 - 3.0 * bound,
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let basis = Basis {
            basic_vars: vec![0],
            var_status: vec![VarStatus::basic(0), VarStatus::AT_LOWER, VarStatus::FIXED],
            dse_weights: None,
        };
        let mut rho = SparseVec::default();
        rho.push(0, 1.0 / 3.0);
        let mut scratch = TableauScratch::new(lp.num_cols, lp.num_rows);
        let spec = TableauExtractSpec {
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
        let cert_opt = extract_tableau_row(&spec, &rho, &mut scratch);
        assert!(cert_opt.is_some(), "expected certified tableau row");
        if let Some(cert) = cert_opt {
            assert!(cert.target_scale_rel > 0.0);
            let span_err = cert.target_scale_rel * (2.0 * bound);
            assert!(
                cert.row_err >= span_err,
                "row_err ({:.3e}) must cover full 2*bound span ({:.3e})",
                cert.row_err,
                span_err
            );
        }
    }
}
