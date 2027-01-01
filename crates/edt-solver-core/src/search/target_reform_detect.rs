use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::{Rat128, gcd_u128, lcm_u128};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_BLOCK_VARS: usize = 64;
const MAX_TARGET_CANDIDATES: usize = 8;
const MAX_NORM_DEN: u128 = 1_000_000;
const ONE_BITS: u64 = 1.0_f64.to_bits();

pub(crate) type NormalizedRangedRow = (Vec<(usize, i64)>, Option<i64>, Option<i64>);
type AuxParentMap = BTreeMap<usize, (u8, usize)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TargetDir {
    MaxTarget,
    MinTarget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalLeRow {
    pub orig_row: usize,
    pub sign: i8,
    pub terms: Vec<(u8, i64)>,
    pub rhs: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedLocalVar {
    pub local_idx: u8,
    pub val: u8,
    pub witness_row: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateCertRow {
    pub orig_row: usize,
    pub le_sign: i8,
    pub lambda: i64,
    pub terms: Vec<(u8, i64)>,
    pub rhs: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateCert {
    pub dir: TargetDir,
    pub rows: Vec<AggregateCertRow>,
    pub alpha: i64,
    pub rhs_sum: i64,
    pub exact_col_sum: bool,
    pub bound: i64,
    pub slack_at_bound: i64,
}

#[derive(Debug, Clone)]
pub struct TargetBlock {
    pub cols: Vec<usize>,
    pub target_row: usize,
    pub target_row_is_eq: bool,
    pub local_le_rows: Vec<LocalLeRow>,
    pub fixed_local: Vec<FixedLocalVar>,
    pub agg_cert: AggregateCert,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossLinearRow {
    pub orig_row: usize,
    pub terms: Vec<(usize, u8, i64)>,
    pub lhs: Option<i64>,
    pub rhs: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxPairWitness {
    pub y_col: usize,
    pub local_u: u8,
    pub parent_row_u: usize,
    pub local_v: u8,
    pub parent_row_v: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairImplication {
    pub block_u: usize,
    pub block_v: usize,
    pub allowed_pairs: Vec<(u8, u8)>,
    pub z_col: usize,
    pub force_row: Option<usize>,
    pub sum_row: usize,
    pub witnesses: Vec<AuxPairWitness>,
}

#[derive(Debug, Clone)]
pub struct CommonTargetModel {
    pub target_col: usize,
    pub dir: TargetDir,
    pub target_lb_int: Option<i64>,
    pub target_ub_int: Option<i64>,
    pub blocks: Vec<TargetBlock>,
    pub cross_rows: Vec<CrossLinearRow>,
    pub pair_implications: Vec<PairImplication>,
    pub initial_target_bound: i64,
}

#[inline]
#[must_use]
pub(crate) fn is_binary_domain_01(v: &Variable) -> bool {
    matches!(v.var_type, VarType::Binary | VarType::Integer)
        && (v.lb == 0.0 || v.lb.to_bits() == ONE_BITS)
        && (v.ub == 0.0 || v.ub.to_bits() == ONE_BITS)
        && v.lb <= v.ub
}

#[inline]
#[must_use]
pub(crate) fn fixed_binary_val(v: &Variable) -> Option<u8> {
    if v.lb == 0.0 && v.ub == 0.0 {
        Some(0)
    } else if v.lb.to_bits() == ONE_BITS && v.ub.to_bits() == ONE_BITS {
        Some(1)
    } else {
        None
    }
}

#[inline]
#[must_use]
pub(crate) fn is_integer_col(v: &Variable) -> bool {
    matches!(v.var_type, VarType::Binary | VarType::Integer)
}

#[must_use]
pub(crate) fn row_has_no_dup_cols(row: &ConstraintRow, num_vars: usize) -> bool {
    let mut seen = BTreeSet::new();
    !row.cols.is_empty()
        && row.cols.len() == row.vals.len()
        && row
            .cols
            .iter()
            .zip(&row.vals)
            .all(|(&c, &v)| c.as_usize() < num_vars && v.is_finite() && seen.insert(c.as_usize()))
}

#[must_use]
pub(crate) fn checked_binom_u128(n: u128, k: u128) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    (1..=k).try_fold(1_u128, |res, i| Some(res.checked_mul(n - k + i)? / i))
}

type ScaledRow = (Vec<(usize, i64)>, [Option<i64>; 2]);

fn scale_row_rats(
    row: &ConstraintRow,
    num_vars: usize,
    sign: i8,
    bounds: [Option<f64>; 2],
) -> Option<ScaledRow> {
    row_has_no_dup_cols(row, num_vars).then_some(())?;
    let sign_r = Rat128::from_i64(i64::from(sign));
    let mut lcm_den = 1_u128;
    let mut upd = |r: Rat128| -> Option<Rat128> {
        let next = lcm_u128(lcm_den, u128::try_from(r.den()).ok()?)?;
        (next <= MAX_NORM_DEN).then(|| {
            lcm_den = next;
            r
        })
    };
    let rats: Vec<(usize, Rat128)> = row
        .cols
        .iter()
        .zip(&row.vals)
        .filter(|&(_, &v)| v != 0.0)
        .map(|(&c, &v)| {
            Some((
                c.as_usize(),
                upd(Rat128::from_f64_exact(v)?.checked_mul(sign_r)?)?,
            ))
        })
        .collect::<Option<_>>()?;
    (!rats.is_empty()).then_some(())?;
    let mut b_rats = [None; 2];
    for (dst, b) in b_rats.iter_mut().zip(bounds) {
        if let Some(bv) = b {
            *dst = Some(upd(Rat128::from_f64_exact(bv)?.checked_mul(sign_r)?)?);
        }
    }
    let (lcm_i, mut g) = (i128::try_from(lcm_den).ok()?, 0_u128);
    let mut scale_one = |r: Rat128| -> Option<i128> {
        let v = r.num().checked_mul(lcm_i / r.den())?;
        g = gcd_u128(g, v.unsigned_abs());
        Some(v)
    };
    let scaled_terms: Vec<(usize, i128)> = rats
        .into_iter()
        .map(|(c, r)| Some((c, scale_one(r)?)))
        .collect::<Option<_>>()?;
    let mut sb = [None; 2];
    for (dst, r) in sb.iter_mut().zip(b_rats) {
        if let Some(rv) = r {
            *dst = Some(scale_one(rv)?);
        }
    }
    let g_i = i128::try_from(g.max(1)).ok()?;
    let mut out: Vec<(usize, i64)> = scaled_terms
        .into_iter()
        .map(|(c, v)| Some((c, i64::try_from(v / g_i).ok()?)))
        .collect::<Option<_>>()?;
    out.sort_unstable_by_key(|&(c, _)| c);
    Some((
        out,
        [
            sb[0].map(|v| i64::try_from(v / g_i)).transpose().ok()?,
            sb[1].map(|v| i64::try_from(v / g_i)).transpose().ok()?,
        ],
    ))
}

#[must_use]
pub(crate) fn normalize_row_side_to_int_le(
    row: &ConstraintRow,
    num_vars: usize,
    bound: f64,
    sign: i8,
) -> Option<(Vec<(usize, i64)>, i64)> {
    (bound.is_finite() && (sign == 1 || sign == -1)).then_some(())?;
    let (terms, [rhs, _]) = scale_row_rats(row, num_vars, sign, [Some(bound), None])?;
    Some((terms, rhs?))
}

#[must_use]
pub(crate) fn normalize_row_to_int_ranged(
    row: &ConstraintRow,
    num_vars: usize,
) -> Option<NormalizedRangedRow> {
    (row.sense != RowSense::Free).then_some(())?;
    let lhs_b = (matches!(row.sense, RowSense::Ge | RowSense::Eq)
        || (row.sense == RowSense::Le && row.lhs.is_finite()))
    .then_some(row.lhs);
    let rhs_b = (matches!(row.sense, RowSense::Le | RowSense::Eq)
        || (row.sense == RowSense::Ge && row.rhs.is_finite()))
    .then_some(row.rhs);
    (lhs_b.is_some() || rhs_b.is_some()).then_some(())?;
    let (terms, [lhs, rhs]) = scale_row_rats(row, num_vars, 1, [lhs_b, rhs_b])?;
    Some((terms, lhs, rhs))
}

#[must_use]
pub(crate) fn match_target_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    target_col: usize,
    dir: TargetDir,
) -> Option<(Vec<usize>, bool)> {
    (row.sense != RowSense::Free
        && (3..=MAX_BLOCK_VARS + 1).contains(&row.cols.len())
        && row_has_no_dup_cols(row, prob.num_vars()))
    .then_some(())?;
    let t_coeff = row
        .cols
        .iter()
        .zip(&row.vals)
        .find(|&(c, _)| c.as_usize() == target_col)
        .and_then(|(_, &v)| (v != 0.0).then(|| Rat128::from_f64_exact(v)).flatten())?;
    let neg_t = t_coeff.checked_neg()?;
    let mut block_cols: Vec<usize> = row
        .cols
        .iter()
        .zip(&row.vals)
        .filter(|&(c, _)| c.as_usize() != target_col)
        .map(|(&c, &v)| {
            let idx = c.as_usize();
            (Rat128::from_f64_exact(v)? == neg_t && is_binary_domain_01(&prob.vars[idx]))
                .then_some(idx)
        })
        .collect::<Option<_>>()?;
    let is_eq = row.sense == RowSense::Eq && row.lhs == 0.0 && row.rhs == 0.0;
    let valid_dir = is_eq
        || match dir {
            TargetDir::MaxTarget => {
                (t_coeff.is_positive() && row.sense == RowSense::Le && row.rhs == 0.0)
                    || (t_coeff.is_negative() && row.sense == RowSense::Ge && row.lhs == 0.0)
            }
            TargetDir::MinTarget => {
                (t_coeff.is_positive() && row.sense == RowSense::Ge && row.lhs == 0.0)
                    || (t_coeff.is_negative() && row.sense == RowSense::Le && row.rhs == 0.0)
            }
        };
    ((2..=MAX_BLOCK_VARS).contains(&block_cols.len()) && valid_dir).then(|| {
        block_cols.sort_unstable();
        (block_cols, is_eq)
    })
}

#[must_use]
pub(crate) fn compute_exact_box_min_excluding(
    prob: &MipProblem,
    mut exclude: impl FnMut(usize) -> bool,
) -> Option<Rat128> {
    prob.vars
        .iter()
        .enumerate()
        .try_fold(Rat128::ZERO, |sum, (idx, var)| {
            let c_min = to_min_val(prob.obj_sense, var.obj);
            if exclude(idx) || c_min == 0.0 {
                return Some(sum);
            }
            let b = if c_min > 0.0 { var.lb } else { var.ub };
            b.is_finite()
                .then(|| {
                    sum.checked_add(
                        Rat128::from_f64_exact(c_min)?.checked_mul(Rat128::from_f64_exact(b)?)?,
                    )
                })
                .flatten()
        })
}

#[must_use]
pub(crate) fn compute_exact_other_box_min(prob: &MipProblem, target_col: usize) -> Option<Rat128> {
    compute_exact_box_min_excluding(prob, |idx| idx == target_col)
}

#[must_use]
pub(crate) fn compute_initial_target_bound(
    dir: TargetDir,
    block_bounds: impl Iterator<Item = i64>,
    target_lb: Option<i64>,
    target_ub: Option<i64>,
) -> Option<i64> {
    match dir {
        TargetDir::MaxTarget => {
            let b = block_bounds.min()?;
            Some(target_ub.map_or(b, |ub| b.min(ub)))
        }
        TargetDir::MinTarget => {
            let b = block_bounds.max()?;
            Some(target_lb.map_or(b, |lb| b.max(lb)))
        }
    }
}

#[inline]
#[must_use]
pub(crate) fn target_violates_opposite_bound(
    dir: TargetDir,
    bound_t: i64,
    target_lb: Option<i64>,
    target_ub: Option<i64>,
) -> bool {
    match dir {
        TargetDir::MaxTarget => target_lb.is_some_and(|lb| bound_t < lb),
        TargetDir::MinTarget => target_ub.is_some_and(|ub| bound_t > ub),
    }
}

fn row_le_sides(row: &ConstraintRow) -> Vec<(f64, i8)> {
    let pairs = match row.sense {
        RowSense::Le | RowSense::Eq => [(row.rhs, 1), (row.lhs, -1)],
        RowSense::Ge => [(row.lhs, -1), (row.rhs, 1)],
        RowSense::Free => return Vec::new(),
    };
    pairs.into_iter().filter(|&(b, _)| b.is_finite()).collect()
}

#[must_use]
pub(crate) fn singleton_row_fixes_binary(
    row: &ConstraintRow,
    col: usize,
    num_vars: usize,
) -> Option<u8> {
    (row.sense != RowSense::Free
        && row.cols.len() == 1
        && row.cols[0].as_usize() == col
        && row_has_no_dup_cols(row, num_vars))
    .then_some(())?;
    let (mut f0, mut f1) = (false, false);
    for (bound, sign) in row_le_sides(row) {
        if let Some((terms, rhs)) = normalize_row_side_to_int_le(row, num_vars, bound, sign)
            && terms.len() == 1
        {
            f0 |= 0 <= rhs && terms[0].1 > rhs;
            f1 |= 0 > rhs && terms[0].1 <= rhs;
        }
    }
    match (f0, f1) {
        (true, false) => Some(0),
        (false, true) => Some(1),
        (false, false) | (true, true) => None,
    }
}

#[must_use]
pub(crate) fn build_cert_from_rows(
    n_w: usize,
    dir: TargetDir,
    rows: Vec<AggregateCertRow>,
) -> Option<AggregateCert> {
    (!rows.is_empty() && n_w > 0).then_some(())?;
    let (mut col_sum, mut rhs_sum) = (vec![0_i64; n_w], 0_i64);
    for row in &rows {
        (row.lambda > 0).then_some(())?;
        rhs_sum = rhs_sum.checked_add(row.lambda.checked_mul(row.rhs)?)?;
        for &(loc, coeff) in &row.terms {
            (usize::from(loc) < n_w && coeff > 0).then_some(())?;
            let slot = &mut col_sum[usize::from(loc)];
            *slot = slot.checked_add(row.lambda.checked_mul(coeff)?)?;
        }
    }
    let (alpha, bound, slack) = match dir {
        TargetDir::MaxTarget => {
            let alpha = *col_sum.iter().min()?;
            (alpha > 0).then_some(())?;
            let bound = Rat128::new(i128::from(rhs_sum), i128::from(alpha))?.floor_i64()?;
            (
                alpha,
                bound,
                rhs_sum.checked_sub(alpha.checked_mul(bound)?)?,
            )
        }
        TargetDir::MinTarget => {
            let alpha = *col_sum.iter().max()?;
            (alpha > 0 && col_sum.iter().all(|&s| s >= 0)).then_some(())?;
            let bound = Rat128::new(i128::from(rhs_sum), i128::from(alpha))?.ceil_i64()?;
            (
                alpha,
                bound,
                alpha.checked_mul(bound)?.checked_sub(rhs_sum)?,
            )
        }
    };
    Some(AggregateCert {
        dir,
        exact_col_sum: col_sum.iter().all(|&s| s == alpha),
        rows,
        alpha,
        rhs_sum,
        bound,
        slack_at_bound: slack,
    })
}

fn cert_rank_key(cert: &AggregateCert) -> (i64, i64, u8, u128, usize) {
    let bound_key = match cert.dir {
        TargetDir::MaxTarget => cert.bound,
        TargetDir::MinTarget => cert.bound.saturating_neg(),
    };
    let (m, s) = (
        cert.rows.len() as u128,
        u128::try_from(cert.slack_at_bound.max(0)).unwrap_or(u128::MAX),
    );
    let space = checked_binom_u128(
        s.saturating_add(m.saturating_sub(u128::from(cert.exact_col_sum))),
        s,
    )
    .unwrap_or(u128::MAX);
    (
        bound_key,
        cert.slack_at_bound,
        u8::from(!cert.exact_col_sum),
        space,
        cert.rows.len(),
    )
}

type PairImpKey = (usize, usize, Vec<(u8, u8)>);

pub(crate) fn local_le_to_agg_row(
    le: LocalLeRow,
    dir: TargetDir,
    lambda: i64,
) -> Option<AggregateCertRow> {
    let (terms, rhs) = match dir {
        TargetDir::MaxTarget => le
            .terms
            .iter()
            .all(|&(_, a)| a > 0)
            .then_some((le.terms, le.rhs))?,
        TargetDir::MinTarget => {
            le.terms.iter().all(|&(_, a)| a < 0).then_some(())?;
            (
                le.terms
                    .into_iter()
                    .map(|(k, a)| a.checked_neg().map(|p| (k, p)))
                    .collect::<Option<_>>()?,
                le.rhs.checked_neg()?,
            )
        }
    };
    Some(AggregateCertRow {
        orig_row: le.orig_row,
        le_sign: le.sign,
        lambda,
        terms,
        rhs,
    })
}

fn select_aggregate_cert(
    n_w: usize,
    dir: TargetDir,
    local_le_rows: &[LocalLeRow],
) -> Option<AggregateCert> {
    let cand_rows: Vec<AggregateCertRow> = local_le_rows
        .iter()
        .filter_map(|r| local_le_to_agg_row(r.clone(), dir, 1))
        .collect();
    (!cand_rows.is_empty()).then_some(())?;
    let mut groups: BTreeMap<(usize, i64, Vec<i64>), Vec<usize>> = BTreeMap::new();
    for (idx, cr) in cand_rows.iter().enumerate() {
        let mut coeffs: Vec<i64> = cr.terms.iter().map(|&(_, a)| a).collect();
        coeffs.sort_unstable();
        groups
            .entry((cr.terms.len(), cr.rhs, coeffs))
            .or_default()
            .push(idx);
    }
    let mut best: Option<AggregateCert> = None;
    let mut try_cand = |indices: &[usize]| {
        if let Some(cert) = build_cert_from_rows(
            n_w,
            dir,
            indices.iter().map(|&i| cand_rows[i].clone()).collect(),
        ) && best
            .as_ref()
            .is_none_or(|prev| cert_rank_key(&cert) < cert_rank_key(prev))
        {
            best = Some(cert);
        }
    };
    let lists: Vec<Vec<usize>> = groups.into_values().collect();
    for list in &lists {
        try_cand(list);
    }
    if lists.len() > 1 {
        try_cand(&(0..cand_rows.len()).collect::<Vec<_>>());
        if lists.len() <= 8 {
            for i in 0..lists.len() {
                for j in (i + 1)..lists.len() {
                    let mut pair = lists[i].clone();
                    pair.extend_from_slice(&lists[j]);
                    try_cand(&pair);
                }
            }
        }
    }
    best
}

fn zero_bound_signs(row: &ConstraintRow, want_ge: bool) -> [f64; 2] {
    let ge_s = if want_ge { 1.0 } else { -1.0 };
    let (ge_ok, le_ok) = (
        row.lhs.is_finite() && row.lhs >= 0.0,
        row.rhs.is_finite() && row.rhs <= 0.0,
    );
    match row.sense {
        RowSense::Ge if ge_ok => [ge_s, 0.0],
        RowSense::Le if le_ok => [-ge_s, 0.0],
        RowSense::Eq => [
            if ge_ok { ge_s } else { 0.0 },
            if le_ok { -ge_s } else { 0.0 },
        ],
        RowSense::Ge | RowSense::Le | RowSense::Free => [0.0, 0.0],
    }
}

#[must_use]
pub(crate) fn match_aux_parent_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    col_block: &[Option<(usize, u8)>],
) -> Option<(usize, u8, Vec<usize>)> {
    (row.sense != RowSense::Free
        && row.cols.len() >= 2
        && row_has_no_dup_cols(row, prob.num_vars()))
    .then_some(())?;
    zero_bound_signs(row, true)
        .into_iter()
        .filter(|&s| s != 0.0)
        .find_map(|sign| {
            let (parent, ys) = row.cols.iter().zip(&row.vals).try_fold(
                (None, Vec::new()),
                |(mut p, mut ys), (&c, &rv)| {
                    let (idx, v) = (c.as_usize(), sign * rv);
                    if v == 0.0 {
                        return Some((p, ys));
                    }
                    if Rat128::from_f64_exact(v)?.is_positive() {
                        p.replace(col_block[idx]?).is_none().then_some((p, ys))
                    } else if col_block[idx].is_none() && prob.vars[idx].lb >= 0.0 {
                        ys.push(idx);
                        Some((p, ys))
                    } else {
                        None
                    }
                },
            )?;
            let (b_id, loc) = parent?;
            (!ys.is_empty()).then_some((b_id, loc, ys))
        })
}

#[must_use]
pub(crate) fn singleton_row_forces_strictly_positive(
    row: &ConstraintRow,
    z_col: usize,
    num_vars: usize,
) -> bool {
    let Some(a) = (row.sense != RowSense::Free
        && row.cols.len() == 1
        && row.cols[0].as_usize() == z_col
        && row_has_no_dup_cols(row, num_vars))
    .then(|| Rat128::from_f64_exact(row.vals[0]))
    .flatten()
    .filter(|r| !r.is_zero()) else {
        return false;
    };
    (matches!(row.sense, RowSense::Ge | RowSense::Eq)
        && a.is_positive()
        && Rat128::from_f64_exact(row.lhs).is_some_and(Rat128::is_positive))
        || (matches!(row.sense, RowSense::Le | RowSense::Eq)
            && a.is_negative()
            && Rat128::from_f64_exact(row.rhs).is_some_and(Rat128::is_negative))
}

#[must_use]
pub(crate) fn match_forced_sum_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    z_col: usize,
    col_block: &[Option<(usize, u8)>],
) -> Option<Vec<usize>> {
    (row.sense != RowSense::Free
        && row.cols.len() >= 2
        && row_has_no_dup_cols(row, prob.num_vars()))
    .then_some(())?;
    zero_bound_signs(row, false)
        .into_iter()
        .filter(|&s| s != 0.0)
        .find_map(|sign| {
            let (saw_z, mut ys) = row.cols.iter().zip(&row.vals).try_fold(
                (false, Vec::new()),
                |(saw_z, mut ys), (&c, &rv)| {
                    let (idx, v) = (c.as_usize(), sign * rv);
                    if v == 0.0 {
                        return Some((saw_z, ys));
                    }
                    let r = Rat128::from_f64_exact(v)?;
                    if idx == z_col {
                        r.is_positive().then_some((true, ys))
                    } else if r.is_positive() {
                        (prob.vars[idx].lb >= 0.0).then_some((saw_z, ys))
                    } else if col_block[idx].is_none() && prob.vars[idx].lb >= 0.0 {
                        ys.push(idx);
                        Some((saw_z, ys))
                    } else {
                        None
                    }
                },
            )?;
            (saw_z && !ys.is_empty()).then(|| {
                ys.sort_unstable();
                ys
            })
        })
}

fn extract_pair_implications(
    prob: &MipProblem,
    target_col: usize,
    col_block: &[Option<(usize, u8)>],
) -> Vec<PairImplication> {
    let n = prob.num_vars();
    let mut aux_parents: Vec<AuxParentMap> = vec![BTreeMap::new(); n];
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if let Some((b_id, loc, ys)) = match_aux_parent_row(prob, row, col_block) {
            for y in ys {
                aux_parents[y].entry(b_id).or_insert((loc, r_idx));
            }
        }
    }
    let mut forced_pos: BTreeMap<usize, Option<usize>> = prob
        .vars
        .iter()
        .enumerate()
        .filter(|&(c, v)| {
            c != target_col && col_block[c].is_none() && v.lb.is_finite() && v.lb > 0.0
        })
        .map(|(c, _)| (c, None))
        .collect();
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if row.cols.len() == 1 {
            let z = row.cols[0].as_usize();
            if z != target_col
                && col_block[z].is_none()
                && !forced_pos.contains_key(&z)
                && singleton_row_forces_strictly_positive(row, z, n)
            {
                forced_pos.insert(z, Some(r_idx));
            }
        }
    }
    if forced_pos.is_empty() {
        return Vec::new();
    }
    let mut z_rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (r_idx, row) in prob
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.cols.len() >= 2 && r.sense != RowSense::Free)
    {
        for &col in &row.cols {
            if forced_pos.contains_key(&col.as_usize()) {
                z_rows.entry(col.as_usize()).or_default().push(r_idx);
            }
        }
    }
    let mut dedup: BTreeMap<PairImpKey, PairImplication> = BTreeMap::new();
    for (&z_col, &force_row) in &forced_pos {
        for &r_idx in z_rows.get(&z_col).into_iter().flatten() {
            let Some(ys) = match_forced_sum_row(prob, &prob.rows[r_idx], z_col, col_block) else {
                continue;
            };
            let mut common: Vec<usize> = aux_parents[ys[0]].keys().copied().collect();
            for &y in &ys[1..] {
                common.retain(|b| aux_parents[y].contains_key(b));
            }
            for i in 0..common.len() {
                for j in (i + 1)..common.len() {
                    let (u, v) = (common[i], common[j]);
                    let (mut pairs, mut witnesses) =
                        (Vec::with_capacity(ys.len()), Vec::with_capacity(ys.len()));
                    for &y in &ys {
                        if let (Some(&(lu, ru)), Some(&(lv, rv))) =
                            (aux_parents[y].get(&u), aux_parents[y].get(&v))
                        {
                            pairs.push((lu, lv));
                            witnesses.push(AuxPairWitness {
                                y_col: y,
                                local_u: lu,
                                parent_row_u: ru,
                                local_v: lv,
                                parent_row_v: rv,
                            });
                        }
                    }
                    pairs.sort_unstable();
                    pairs.dedup();
                    dedup
                        .entry((u, v, pairs.clone()))
                        .or_insert(PairImplication {
                            block_u: u,
                            block_v: v,
                            allowed_pairs: pairs,
                            z_col,
                            force_row,
                            sum_row: r_idx,
                            witnesses,
                        });
                }
            }
        }
    }
    dedup.into_values().collect()
}

fn find_target_candidates(prob: &MipProblem) -> Vec<(usize, TargetDir)> {
    let (mut unb_cnt, mut unb_col) = (0usize, None);
    for (idx, var) in prob.vars.iter().enumerate() {
        let c = to_min_val(prob.obj_sense, var.obj);
        if c != 0.0 && !(if c > 0.0 { var.lb } else { var.ub }).is_finite() {
            unb_cnt += 1;
            unb_col = Some(idx);
        }
    }
    if unb_cnt > 1 {
        return Vec::new();
    }
    prob.vars
        .iter()
        .enumerate()
        .filter(|&(idx, var)| unb_col.is_none_or(|u| idx == u) && is_integer_col(var))
        .filter_map(|(idx, var)| {
            let c = to_min_val(prob.obj_sense, var.obj);
            let r = (c != 0.0).then(|| Rat128::from_f64_exact(c)).flatten()?;
            Some((
                idx,
                if r.is_negative() {
                    TargetDir::MaxTarget
                } else {
                    TargetDir::MinTarget
                },
            ))
        })
        .take(MAX_TARGET_CANDIDATES)
        .collect()
}

#[must_use]
pub fn passes_cheap_screen(prob: &MipProblem) -> bool {
    prob.num_vars() >= 5
        && prob.num_rows() >= 3
        && find_target_candidates(prob)
            .into_iter()
            .any(|(t_col, dir)| {
                let (mut block_of_col, mut block_count) =
                    (vec![usize::MAX; prob.num_vars()], 0usize);
                for row in &prob.rows {
                    if let Some((bcols, _)) = match_target_row(prob, row, t_col, dir)
                        && bcols.iter().all(|&c| block_of_col[c] == usize::MAX)
                    {
                        for &c in &bcols {
                            block_of_col[c] = block_count;
                        }
                        block_count += 1;
                    }
                }
                block_count >= 2
                    && prob.rows.iter().any(|row| {
                        row.sense != RowSense::Free
                            && row.cols.len() >= 2
                            && block_of_col[row.cols[0].as_usize()] != usize::MAX
                            && row.cols.iter().all(|c| {
                                block_of_col[c.as_usize()] == block_of_col[row.cols[0].as_usize()]
                            })
                    })
            })
}

type PartitionedRows = (
    Vec<Vec<LocalLeRow>>,
    Vec<Vec<FixedLocalVar>>,
    Vec<CrossLinearRow>,
);

fn partition_block_and_cross_rows(
    prob: &MipProblem,
    raw_blocks: &[(usize, Vec<usize>, bool)],
    col_block: &[Option<(usize, u8)>],
) -> Option<PartitionedRows> {
    let (num_vars, num_blocks) = (prob.num_vars(), raw_blocks.len());
    let (mut local_le, mut fixed_local, mut cross_rows) = (
        vec![Vec::new(); num_blocks],
        vec![Vec::new(); num_blocks],
        Vec::new(),
    );
    for (b_id, (_, bcols, _)) in raw_blocks.iter().enumerate() {
        for (loc, &c) in bcols.iter().enumerate() {
            if let Some(val) = fixed_binary_val(&prob.vars[c]) {
                fixed_local[b_id].push(FixedLocalVar {
                    local_idx: u8::try_from(loc).ok()?,
                    val,
                    witness_row: None,
                });
            }
        }
    }
    let target_rows: BTreeSet<usize> = raw_blocks.iter().map(|&(r, _, _)| r).collect();
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if target_rows.contains(&r_idx)
            || row.sense == RowSense::Free
            || !row_has_no_dup_cols(row, num_vars)
        {
            continue;
        }
        let Some((b0, multi)) = row
            .cols
            .iter()
            .try_fold((None, false), |(first, multi), &c| {
                let (b_id, _) = col_block[c.as_usize()]?;
                Some(match first {
                    None => (Some(b_id), false),
                    Some(p) => (Some(p), multi || p != b_id),
                })
            })
            .and_then(|(f, m)| f.map(|b0| (b0, m)))
        else {
            continue;
        };
        if !multi {
            if row.cols.len() == 1 {
                let c = row.cols[0].as_usize();
                if let (Some((_, loc)), Some(val)) =
                    (col_block[c], singleton_row_fixes_binary(row, c, num_vars))
                {
                    fixed_local[b0].push(FixedLocalVar {
                        local_idx: loc,
                        val,
                        witness_row: Some(r_idx),
                    });
                }
            } else {
                for (bound, sign) in row_le_sides(row) {
                    if let Some((orig_terms, rhs)) =
                        normalize_row_side_to_int_le(row, num_vars, bound, sign)
                    {
                        let mut terms: Vec<(u8, i64)> = orig_terms
                            .into_iter()
                            .filter_map(|(c, a)| col_block[c].map(|(_, l)| (l, a)))
                            .collect();
                        terms.sort_unstable_by_key(|&(l, _)| l);
                        local_le[b0].push(LocalLeRow {
                            orig_row: r_idx,
                            sign,
                            terms,
                            rhs,
                        });
                    }
                }
            }
        } else if let Some((orig_terms, lhs, rhs)) = normalize_row_to_int_ranged(row, num_vars) {
            let mut terms: Vec<(usize, u8, i64)> = orig_terms
                .into_iter()
                .filter_map(|(c, a)| col_block[c].map(|(b, l)| (b, l, a)))
                .collect();
            terms.sort_unstable_by_key(|&(b, l, _)| (b, l));
            cross_rows.push(CrossLinearRow {
                orig_row: r_idx,
                terms,
                lhs,
                rhs,
            });
        }
    }
    Some((local_le, fixed_local, cross_rows))
}

fn try_extract_for_target(
    prob: &MipProblem,
    target_col: usize,
    dir: TargetDir,
) -> Option<CommonTargetModel> {
    Rat128::from_f64_exact(to_min_val(prob.obj_sense, prob.obj_offset))?;
    compute_exact_other_box_min(prob, target_col)?;
    let (mut raw_blocks, mut col_block) = (Vec::new(), vec![None; prob.num_vars()]);
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if let Some((bcols, is_eq)) = match_target_row(prob, row, target_col, dir) {
            bcols
                .iter()
                .all(|&c| col_block[c].is_none())
                .then_some(())?;
            let b_id = raw_blocks.len();
            for (loc, &c) in bcols.iter().enumerate() {
                col_block[c] = Some((b_id, u8::try_from(loc).ok()?));
            }
            raw_blocks.push((r_idx, bcols, is_eq));
        }
    }
    (raw_blocks.len() >= 2).then_some(())?;
    let (mut local_le, mut fixed_local, cross_rows) =
        partition_block_and_cross_rows(prob, &raw_blocks, &col_block)?;
    let blocks: Vec<TargetBlock> = raw_blocks
        .into_iter()
        .enumerate()
        .map(|(b_id, (t_row, bcols, is_eq))| {
            let agg_cert = select_aggregate_cert(bcols.len(), dir, &local_le[b_id])?;
            Some(TargetBlock {
                cols: bcols,
                target_row: t_row,
                target_row_is_eq: is_eq,
                local_le_rows: std::mem::take(&mut local_le[b_id]),
                fixed_local: std::mem::take(&mut fixed_local[b_id]),
                agg_cert,
            })
        })
        .collect::<Option<_>>()?;
    let tv = &prob.vars[target_col];
    let (target_lb_int, target_ub_int) = (
        Rat128::from_f64_exact(tv.lb).and_then(Rat128::ceil_i64),
        Rat128::from_f64_exact(tv.ub).and_then(Rat128::floor_i64),
    );
    let initial_target_bound = compute_initial_target_bound(
        dir,
        blocks.iter().map(|b| b.agg_cert.bound),
        target_lb_int,
        target_ub_int,
    )?;
    Some(CommonTargetModel {
        target_col,
        dir,
        target_lb_int,
        target_ub_int,
        blocks,
        cross_rows,
        pair_implications: extract_pair_implications(prob, target_col, &col_block),
        initial_target_bound,
    })
}

pub(crate) fn detect_common_target_model_screened(prob: &MipProblem) -> Option<CommonTargetModel> {
    find_target_candidates(prob)
        .into_iter()
        .find_map(|(c, d)| try_extract_for_target(prob, c, d))
}

#[must_use]
pub fn detect_common_target_model(prob: &MipProblem) -> Option<CommonTargetModel> {
    passes_cheap_screen(prob)
        .then(|| detect_common_target_model_screened(prob))
        .flatten()
}
