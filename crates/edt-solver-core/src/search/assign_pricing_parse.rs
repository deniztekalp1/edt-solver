//! Row parsing and exact rational-to-integer resource scaling for assignment detection.

use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{JobSense, ResourceKind, ScaledResource};

pub(super) const TOL: f64 = 1e-12;

pub(super) struct ParsedResourceRow {
    pub(super) row_idx: usize,
    pub(super) kind: ResourceKind,
    pub(super) slack_col: Option<usize>,
    pub(super) alpha: Rat128,
    pub(super) penalty: Rat128,
    pub(super) cap: Rat128,
    pub(super) terms: Vec<(usize, Rat128)>,
}

#[inline]
pub(super) const fn obj_min_sign(sense: ObjSense) -> f64 {
    match sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    }
}

#[inline]
pub(super) fn is_fixed_var(var: &Variable) -> bool {
    var.lb.is_finite() && var.ub.is_finite() && (var.ub - var.lb).abs() <= TOL
}

#[inline]
pub(super) fn is_bin01_var(var: &Variable) -> bool {
    matches!(var.var_type, VarType::Binary | VarType::Integer)
        && var.lb.abs() <= TOL
        && (var.ub - 1.0).abs() <= TOL
}

#[inline]
pub(super) fn is_overflow_slack_candidate(var: &Variable, min_sign: f64) -> bool {
    matches!(var.var_type, VarType::Continuous | VarType::Integer)
        && var.lb.abs() <= TOL
        && !var.ub.is_finite()
        && var.ub.is_sign_positive()
        && var.obj.is_finite()
        && min_sign * var.obj >= -TOL
}

fn fixed_row_adjustment(row: &ConstraintRow, fixed_val: &[Option<Rat128>]) -> Option<Rat128> {
    let mut sum = Rat128::ZERO;
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        if v != 0.0
            && let Some(fv) = fixed_val[c.as_usize()]
        {
            sum = sum.checked_add(Rat128::from_f64_exact(v)?.checked_mul(fv)?)?;
        }
    }
    Some(sum)
}

pub(super) struct FixedScan {
    pub(super) base_offset: Rat128,
    pub(super) fixed_val: Vec<Option<Rat128>>,
    pub(super) fixed_vars: Vec<(usize, Rat128)>,
    pub(super) all_fixed_exact: bool,
    pub(super) col_deg: Vec<usize>,
}

pub(super) fn collect_fixed_and_degrees(prob: &MipProblem, min_sign: f64) -> Option<FixedScan> {
    let n_vars = prob.num_vars();
    let mut base_offset = Rat128::from_f64_exact(min_sign * prob.obj_offset)?;
    let mut fixed_val = vec![None; n_vars];
    let mut fixed_vars = Vec::new();
    let mut all_fixed_exact = true;
    for (j, var) in prob.vars.iter().enumerate() {
        if is_fixed_var(var) {
            if let (Some(v), Some(c)) = (
                Rat128::from_f64_exact(var.lb),
                Rat128::from_f64_exact(min_sign * var.obj),
            ) {
                base_offset = base_offset.checked_add(c.checked_mul(v)?)?;
                fixed_val[j] = Some(v);
                fixed_vars.push((j, v));
            } else {
                all_fixed_exact = false;
            }
        }
    }
    let mut col_deg = vec![0usize; n_vars];
    let mut work = n_vars as u64;
    for row in &prob.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
            work += 1;
            if v != 0.0 && fixed_val[c.as_usize()].is_none() {
                col_deg[c.as_usize()] += 1;
            }
        }
    }
    crate::work::add(work);
    Some(FixedScan {
        base_offset,
        fixed_val,
        fixed_vars,
        all_fixed_exact,
        col_deg,
    })
}

pub(super) fn try_parse_resource_row(
    prob: &MipProblem,
    row_idx: usize,
    col_deg: Option<&[usize]>,
    fixed_val: &[Option<Rat128>],
    min_sign: f64,
    require_slack: bool,
) -> Option<ParsedResourceRow> {
    let row = &prob.rows[row_idx];
    let (flip, flip_r, raw_cap) = match row.sense {
        RowSense::Le if !row.lhs.is_finite() && row.rhs.is_finite() => (1.0, Rat128::ONE, row.rhs),
        RowSense::Ge if row.lhs.is_finite() && !row.rhs.is_finite() => {
            (-1.0, Rat128::from_i64(-1), -row.lhs)
        }
        _ => return None,
    };
    let fixed_adj = fixed_row_adjustment(row, fixed_val)?;
    let cap = Rat128::from_f64_exact(raw_cap)?.checked_sub(fixed_adj.checked_mul(flip_r)?)?;
    if cap.is_negative() {
        return None;
    }

    let mut slack: Option<(usize, Rat128, Rat128, VarType)> = None;
    let mut terms = Vec::new();
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        if v == 0.0 {
            continue;
        }
        let col = c.as_usize();
        if fixed_val[col].is_some() {
            continue;
        }
        let var = &prob.vars[col];
        let a = Rat128::from_f64_exact(v * flip)?;
        if a.is_negative() {
            let deg_ok = col_deg.is_some_and(|d| d[col] == 1);
            if !require_slack
                || slack.is_some()
                || !deg_ok
                || !is_overflow_slack_candidate(var, min_sign)
            {
                return None;
            }
            let alpha = a.checked_neg()?;
            let c_min = Rat128::from_f64_exact(min_sign * var.obj)?;
            if c_min.is_negative() {
                return None;
            }
            slack = Some((col, alpha, c_min.checked_div(alpha)?, var.var_type));
        } else if a.is_positive() {
            if !is_bin01_var(var) {
                return None;
            }
            terms.push((col, a));
        }
    }
    if terms.is_empty() {
        return None;
    }
    if require_slack {
        let (slack_col, alpha, penalty, vt) = slack?;
        if vt == VarType::Integer
            && (cap.checked_div(alpha)?.den() != 1
                || terms
                    .iter()
                    .any(|&(_, w)| w.checked_div(alpha).is_none_or(|q| q.den() != 1)))
        {
            return None;
        }
        Some(ParsedResourceRow {
            row_idx,
            kind: ResourceKind::Overflow,
            slack_col: Some(slack_col),
            alpha,
            penalty,
            cap,
            terms,
        })
    } else {
        Some(ParsedResourceRow {
            row_idx,
            kind: ResourceKind::Hard,
            slack_col: None,
            alpha: Rat128::ONE,
            penalty: Rat128::ZERO,
            cap,
            terms,
        })
    }
}

pub(super) fn try_parse_job_row(
    prob: &MipProblem,
    row_idx: usize,
    fixed_val: &[Option<Rat128>],
) -> Option<(JobSense, Vec<usize>)> {
    let row = &prob.rows[row_idx];
    let adj = fixed_row_adjustment(row, fixed_val)?;
    let neg_one = Rat128::from_i64(-1);
    let (sense, sign) = match row.sense {
        RowSense::Eq if row.lhs.is_finite() && row.rhs.is_finite() => {
            let l = Rat128::from_f64_exact(row.lhs)?.checked_sub(adj)?;
            let r = Rat128::from_f64_exact(row.rhs)?.checked_sub(adj)?;
            if l == Rat128::ONE && r == Rat128::ONE {
                (JobSense::Eq, Rat128::ONE)
            } else if l == neg_one && r == neg_one {
                (JobSense::Eq, neg_one)
            } else {
                return None;
            }
        }
        RowSense::Ge if row.lhs.is_finite() && !row.rhs.is_finite() => {
            let l = Rat128::from_f64_exact(row.lhs)?.checked_sub(adj)?;
            if l == Rat128::ONE {
                (JobSense::Ge, Rat128::ONE)
            } else {
                return None;
            }
        }
        RowSense::Le if !row.lhs.is_finite() && row.rhs.is_finite() => {
            let r = Rat128::from_f64_exact(row.rhs)?.checked_sub(adj)?;
            if r == neg_one {
                (JobSense::Ge, neg_one)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    let mut cols = Vec::new();
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        if v == 0.0 || fixed_val[c.as_usize()].is_some() {
            continue;
        }
        let col = c.as_usize();
        if Rat128::from_f64_exact(v)? != sign || !is_bin01_var(&prob.vars[col]) {
            return None;
        }
        cols.push(col);
    }
    (cols.len() >= 2).then_some((sense, cols))
}

pub(super) fn try_parse_machine_card_row(
    row: &ConstraintRow,
    fixed_val: &[Option<Rat128>],
    machine_bin_count: usize,
) -> Option<(Option<usize>, Option<usize>)> {
    let adj = fixed_row_adjustment(row, fixed_val)?;
    let (mut non_fixed, mut sign) = (0usize, None);
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        if v == 0.0 || fixed_val[c.as_usize()].is_some() {
            continue;
        }
        let a = Rat128::from_f64_exact(v)?;
        if a != Rat128::ONE && a != Rat128::from_i64(-1) {
            return None;
        }
        if sign.is_some_and(|s| s != a) {
            return None;
        }
        sign = Some(a);
        non_fixed += 1;
    }
    if non_fixed != machine_bin_count {
        return None;
    }
    let flip = sign? != Rat128::ONE;
    let bound_rat = |b: f64| -> Option<Option<Rat128>> {
        if !b.is_finite() {
            return Some(None);
        }
        let diff = Rat128::from_f64_exact(b)?.checked_sub(adj)?;
        Some(Some(if flip { diff.checked_neg()? } else { diff }))
    };
    let (eff_l, eff_r) = if flip {
        (bound_rat(row.rhs)?, bound_rat(row.lhs)?)
    } else {
        (bound_rat(row.lhs)?, bound_rat(row.rhs)?)
    };
    let min_c = match eff_l {
        Some(v) => Some(usize::try_from(v.ceil_i64()?.max(0)).ok()?),
        None => None,
    };
    let max_c = match eff_r {
        Some(v) => Some(usize::try_from(v.floor_i64()?).ok()?),
        None => None,
    };
    Some((min_c, max_c))
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    (a / gcd_u128(a, b)).checked_mul(b)
}

pub(super) fn scale_resource(
    kind: ResourceKind,
    cap: Rat128,
    penalty: Rat128,
    weights: &[Rat128],
) -> Option<ScaledResource> {
    let mut lcm_den = u128::try_from(cap.den()).ok()?;
    for &w in weights {
        if !w.is_zero() {
            lcm_den = lcm_u128(lcm_den, u128::try_from(w.den()).ok()?)?;
        }
    }
    let lcm_i128 = i128::try_from(lcm_den).ok()?;
    let lcm_rat = Rat128::from_i128(lcm_i128);
    let cap_s = cap.checked_mul(lcm_rat)?;
    if cap_s.den() != 1 || cap_s.num() < 0 {
        return None;
    }
    let raw_cap = u128::try_from(cap_s.num()).ok()?;
    let mut raw_w = Vec::with_capacity(weights.len());
    let mut g = raw_cap;
    for &w in weights {
        let ws = w.checked_mul(lcm_rat)?;
        if ws.den() != 1 || ws.num() < 0 {
            return None;
        }
        let wu = u128::try_from(ws.num()).ok()?;
        g = gcd_u128(g, wu);
        raw_w.push(wu);
    }
    let g = g.max(1);
    let cap_u64 = u64::try_from(raw_cap / g).ok()?;
    let mut scaled_w = Vec::with_capacity(raw_w.len());
    for wu in raw_w {
        scaled_w.push(u64::try_from(wu / g).ok()?);
    }
    let scaled_penalty = if kind == ResourceKind::Overflow {
        penalty.checked_mul(Rat128::new(i128::try_from(g).ok()?, lcm_i128)?)?
    } else {
        Rat128::ZERO
    };
    Some(ScaledResource {
        kind,
        cap: cap_u64,
        scaled_penalty,
        weights: scaled_w,
    })
}

pub(super) fn is_all_fixed_row_satisfied(
    row: &ConstraintRow,
    fixed_val: &[Option<Rat128>],
) -> bool {
    let mut sum = Rat128::ZERO;
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        if v == 0.0 {
            continue;
        }
        let (Some(fv), Some(a)) = (fixed_val[c.as_usize()], Rat128::from_f64_exact(v)) else {
            return false;
        };
        let Some(next) = a.checked_mul(fv).and_then(|p| sum.checked_add(p)) else {
            return false;
        };
        sum = next;
    }
    let lhs_ok = !row.lhs.is_finite() || Rat128::from_f64_exact(row.lhs).is_some_and(|l| sum >= l);
    let rhs_ok = !row.rhs.is_finite() || Rat128::from_f64_exact(row.rhs).is_some_and(|r| sum <= r);
    lhs_ok && rhs_ok
}
