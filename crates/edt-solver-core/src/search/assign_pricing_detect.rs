use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::rational::{Rat128, gcd_u128, lcm_u128};
use std::collections::BTreeMap;

const TOL: f64 = 1e-12;
const MAX_MACHINES: usize = 4_096;
const MAX_JOBS: usize = 4_096;
const MAX_RESOURCES_PER_MACHINE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCoverage {
    Complete,
    Partial,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum JobSense {
    Eq,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ResourceKind {
    Overflow,
    Hard,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssignmentJob {
    pub job_idx: usize,
    pub row_idx: usize,
    pub sense: JobSense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct AllowedJob {
    pub job_idx: usize,
    pub direct_cost: Rat128,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScaledResource {
    pub kind: ResourceKind,
    pub cap: u64,
    pub scaled_penalty: Rat128,
    pub weights: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalResource {
    pub row_idx: usize,
    pub kind: ResourceKind,
    pub slack_col: Option<usize>,
    pub alpha: Rat128,
    pub orig_cap: Rat128,
    pub orig_weights: Vec<Rat128>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalMachine {
    pub machine_idx: usize,
    pub job_cols: Vec<Option<usize>>,
    pub resources: Vec<PhysicalResource>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineType {
    pub type_id: usize,
    pub multiplicity: usize,
    pub min_card: usize,
    pub max_card: usize,
    pub allowed_jobs: Vec<AllowedJob>,
    pub resources: Vec<ScaledResource>,
    pub physical_machines: Vec<PhysicalMachine>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssignmentModel {
    pub coverage: ModelCoverage,
    pub num_vars: usize,
    pub num_rows: usize,
    pub base_min_offset: Rat128,
    pub fixed_vars: Vec<(usize, Rat128)>,
    pub jobs: Vec<AssignmentJob>,
    pub machine_types: Vec<MachineType>,
    pub num_physical_machines: usize,
}

#[inline]
const fn obj_min_sign(sense: ObjSense) -> f64 {
    match sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    }
}

#[inline]
fn is_fixed_var(v: &Variable) -> bool {
    v.lb.is_finite() && v.ub.is_finite() && (v.ub - v.lb).abs() <= TOL
}

#[inline]
fn is_bin01_var(v: &Variable) -> bool {
    matches!(v.var_type, VarType::Binary | VarType::Integer)
        && v.lb.abs() <= TOL
        && (v.ub - 1.0).abs() <= TOL
}

#[inline]
fn is_overflow_slack_candidate(v: &Variable, min_sign: f64) -> bool {
    matches!(v.var_type, VarType::Continuous | VarType::Integer)
        && v.lb.abs() <= TOL
        && !v.ub.is_finite()
        && v.ub.is_sign_positive()
        && v.obj.is_finite()
        && min_sign * v.obj >= -TOL
}

#[inline]
fn row_le_flip(row: &ConstraintRow) -> Option<(f64, Rat128, f64)> {
    match row.sense {
        RowSense::Le if !row.lhs.is_finite() && row.rhs.is_finite() => {
            Some((1.0, Rat128::ONE, row.rhs))
        }
        RowSense::Ge if row.lhs.is_finite() && !row.rhs.is_finite() => {
            Some((-1.0, Rat128::from_i64(-1), -row.lhs))
        }
        RowSense::Le | RowSense::Ge | RowSense::Eq | RowSense::Free => None,
    }
}

fn cheap_is_assign_row(prob: &MipProblem, row: &ConstraintRow, work: &mut u64) -> bool {
    let sign = match row.sense {
        RowSense::Eq if (row.lhs - 1.0).abs() <= TOL && (row.rhs - 1.0).abs() <= TOL => 1.0,
        RowSense::Eq if (row.lhs + 1.0).abs() <= TOL && (row.rhs + 1.0).abs() <= TOL => -1.0,
        RowSense::Ge if (row.lhs - 1.0).abs() <= TOL && !row.rhs.is_finite() => 1.0,
        RowSense::Le if !row.lhs.is_finite() && (row.rhs + 1.0).abs() <= TOL => -1.0,
        RowSense::Eq | RowSense::Ge | RowSense::Le | RowSense::Free => return false,
    };
    row.cols.len() >= 2
        && row
            .cols
            .iter()
            .zip(&row.vals)
            .try_fold(0usize, |bins, (&c, &v)| {
                *work += 1;
                if v == 0.0 {
                    return Some(bins);
                }
                let var = &prob.vars[c.as_usize()];
                if is_fixed_var(var) {
                    (var.lb.abs() <= TOL).then_some(bins)
                } else {
                    ((v * sign - 1.0).abs() <= TOL && is_bin01_var(var)).then_some(bins + 1)
                }
            })
            .is_some_and(|bins| bins >= 2)
}

fn cheap_is_overflow_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    min_sign: f64,
    work: &mut u64,
) -> bool {
    let Some((flip, _, _)) = row_le_flip(row) else {
        return false;
    };
    row.cols.len() >= 2
        && row
            .cols
            .iter()
            .zip(&row.vals)
            .try_fold((0usize, 0usize), |(slacks, bins), (&c, &v)| {
                *work += 1;
                let var = &prob.vars[c.as_usize()];
                let a = v * flip;
                if v == 0.0 || is_fixed_var(var) {
                    Some((slacks, bins))
                } else if a < -TOL {
                    (slacks == 0 && is_overflow_slack_candidate(var, min_sign)).then_some((1, bins))
                } else if a > TOL {
                    is_bin01_var(var).then_some((slacks, bins + 1))
                } else {
                    Some((slacks, bins))
                }
            })
            .is_some_and(|(slacks, bins)| slacks == 1 && bins >= 1)
}

/// Fast zero-allocation O(m) screen rejecting models without assignment and overflow rows.
#[must_use]
pub fn passes_cheap_screen(prob: &MipProblem) -> bool {
    if prob.num_vars() < 4 || prob.num_rows() < 3 {
        crate::work::add(1);
        return false;
    }
    let min_sign = obj_min_sign(prob.obj_sense);
    let (mut work, mut assign_rows, mut overflow_rows) = (0u64, 0usize, 0usize);
    for row in &prob.rows {
        work += 1;
        if row.sense != RowSense::Free {
            if assign_rows < 2 && cheap_is_assign_row(prob, row, &mut work) {
                assign_rows += 1;
            } else if overflow_rows < 1 && cheap_is_overflow_row(prob, row, min_sign, &mut work) {
                overflow_rows += 1;
            }
            if assign_rows >= 2 && overflow_rows >= 1 {
                crate::work::add(work.max(1));
                return true;
            }
        }
    }
    crate::work::add(work.max(1));
    false
}

fn fixed_row_adjustment(row: &ConstraintRow, fixed_val: &[Option<Rat128>]) -> Option<Rat128> {
    row.cols
        .iter()
        .zip(&row.vals)
        .try_fold(Rat128::ZERO, |acc, (&c, &v)| {
            match (v != 0.0, fixed_val[c.as_usize()]) {
                (true, Some(fv)) => acc.checked_add(Rat128::from_f64_exact(v)?.checked_mul(fv)?),
                _ => Some(acc),
            }
        })
}

struct ParsedResourceRow {
    row_idx: usize,
    kind: ResourceKind,
    slack_col: Option<usize>,
    alpha: Rat128,
    penalty: Rat128,
    cap: Rat128,
    terms: Vec<(usize, Rat128)>,
}

fn try_parse_resource_row(
    prob: &MipProblem,
    row_idx: usize,
    col_deg: Option<&[usize]>,
    fixed_val: &[Option<Rat128>],
    min_sign: f64,
    require_slack: bool,
) -> Option<ParsedResourceRow> {
    let row = &prob.rows[row_idx];
    let (flip, flip_r, raw_cap) = row_le_flip(row)?;
    let cap = Rat128::from_f64_exact(raw_cap)?
        .checked_sub(fixed_row_adjustment(row, fixed_val)?.checked_mul(flip_r)?)?;
    if cap.is_negative() {
        return None;
    }
    let (mut slack, mut terms) = (None, Vec::new());
    for (&c, &v) in row.cols.iter().zip(&row.vals) {
        let col = c.as_usize();
        if v == 0.0 || fixed_val[col].is_some() {
            continue;
        }
        let var = &prob.vars[col];
        let a = Rat128::from_f64_exact(v * flip)?;
        if a.is_negative() {
            if !require_slack
                || slack.is_some()
                || col_deg.is_none_or(|d| d[col] != 1)
                || !is_overflow_slack_candidate(var, min_sign)
            {
                return None;
            }
            let alpha = a.checked_neg()?;
            let c_min = Rat128::from_f64_exact(min_sign * var.obj)?;
            (!c_min.is_negative()).then_some(())?;
            slack = Some((col, alpha, c_min.checked_div(alpha)?, var.var_type));
        } else if a.is_positive() {
            is_bin01_var(var).then_some(())?;
            terms.push((col, a));
        }
    }
    (!terms.is_empty()).then_some(())?;
    if !require_slack {
        return Some(ParsedResourceRow {
            row_idx,
            kind: ResourceKind::Hard,
            slack_col: None,
            alpha: Rat128::ONE,
            penalty: Rat128::ZERO,
            cap,
            terms,
        });
    }
    let (slack_col, alpha, penalty, vt) = slack?;
    let int_ok = vt != VarType::Integer
        || (cap.checked_div(alpha)?.den() == 1
            && terms
                .iter()
                .all(|&(_, w)| w.checked_div(alpha).is_some_and(|q| q.den() == 1)));
    int_ok.then_some(ParsedResourceRow {
        row_idx,
        kind: ResourceKind::Overflow,
        slack_col: Some(slack_col),
        alpha,
        penalty,
        cap,
        terms,
    })
}

fn try_parse_job_row(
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
            (Rat128::from_f64_exact(row.lhs)?.checked_sub(adj)? == Rat128::ONE)
                .then_some((JobSense::Ge, Rat128::ONE))?
        }
        RowSense::Le if !row.lhs.is_finite() && row.rhs.is_finite() => {
            (Rat128::from_f64_exact(row.rhs)?.checked_sub(adj)? == neg_one)
                .then_some((JobSense::Ge, neg_one))?
        }
        RowSense::Eq | RowSense::Ge | RowSense::Le | RowSense::Free => return None,
    };
    let cols: Vec<usize> = row
        .cols
        .iter()
        .zip(&row.vals)
        .filter(|&(&c, &v)| v != 0.0 && fixed_val[c.as_usize()].is_none())
        .map(|(&c, &v)| {
            let col = c.as_usize();
            (Rat128::from_f64_exact(v)? == sign && is_bin01_var(&prob.vars[col])).then_some(col)
        })
        .collect::<Option<_>>()?;
    (cols.len() >= 2).then_some((sense, cols))
}

fn try_parse_machine_card_row(
    row: &ConstraintRow,
    fixed_val: &[Option<Rat128>],
    machine_bin_count: usize,
) -> Option<(Option<usize>, Option<usize>)> {
    let adj = fixed_row_adjustment(row, fixed_val)?;
    let (non_fixed, sign) = row
        .cols
        .iter()
        .zip(&row.vals)
        .filter(|&(&c, &v)| v != 0.0 && fixed_val[c.as_usize()].is_none())
        .try_fold((0usize, None), |(cnt, s), (_, &v)| {
            let a = Rat128::from_f64_exact(v)?;
            ((a == Rat128::ONE || a == Rat128::from_i64(-1)) && s.is_none_or(|p| p == a))
                .then_some((cnt + 1, Some(a)))
        })?;
    (non_fixed == machine_bin_count).then_some(())?;
    let flip = sign? != Rat128::ONE;
    let bound_rat = |b: f64| -> Option<Option<Rat128>> {
        if !b.is_finite() {
            return Some(None);
        }
        let d = Rat128::from_f64_exact(b)?.checked_sub(adj)?;
        Some(Some(if flip { d.checked_neg()? } else { d }))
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

fn scale_resource(
    kind: ResourceKind,
    cap: Rat128,
    penalty: Rat128,
    weights: &[Rat128],
) -> Option<ScaledResource> {
    let lcm_den = weights
        .iter()
        .filter(|w| !w.is_zero())
        .try_fold(u128::try_from(cap.den()).ok()?, |acc, &w| {
            lcm_u128(acc, u128::try_from(w.den()).ok()?)
        })?;
    let lcm_i128 = i128::try_from(lcm_den).ok()?;
    let lcm_rat = Rat128::from_i128(lcm_i128);
    let to_nonneg_u128 = |r: Rat128| -> Option<u128> {
        let s = r.checked_mul(lcm_rat)?;
        (s.den() == 1 && s.num() >= 0)
            .then(|| u128::try_from(s.num()).ok())
            .flatten()
    };
    let raw_cap = to_nonneg_u128(cap)?;
    let raw_w: Vec<u128> = weights
        .iter()
        .map(|&w| to_nonneg_u128(w))
        .collect::<Option<_>>()?;
    let g = raw_w
        .iter()
        .fold(raw_cap, |acc, &wu| gcd_u128(acc, wu))
        .max(1);
    let scaled_w = raw_w
        .into_iter()
        .map(|wu| u64::try_from(wu / g).ok())
        .collect::<Option<_>>()?;
    let scaled_penalty = if kind == ResourceKind::Overflow {
        penalty.checked_mul(Rat128::new(i128::try_from(g).ok()?, lcm_i128)?)?
    } else {
        Rat128::ZERO
    };
    Some(ScaledResource {
        kind,
        cap: u64::try_from(raw_cap / g).ok()?,
        scaled_penalty,
        weights: scaled_w,
    })
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

struct MachineDraft {
    min_card: usize,
    max_card: usize,
    job_to_col: BTreeMap<usize, usize>,
    resources: Vec<(ScaledResource, PhysicalResource)>,
}

fn push_parsed_resource(
    draft: &mut MachineDraft,
    col_job: &[Option<usize>],
    res: ParsedResourceRow,
) -> Option<()> {
    let allowed: Vec<usize> = draft.job_to_col.keys().copied().collect();
    let mut weights = vec![Rat128::ZERO; allowed.len()];
    for (col, w) in res.terms {
        let pos = allowed.binary_search(&col_job[col]?).ok()?;
        weights[pos] = weights[pos].checked_add(w)?;
    }
    let scaled = scale_resource(res.kind, res.cap, res.penalty, &weights)?;
    draft.resources.push((
        scaled,
        PhysicalResource {
            row_idx: res.row_idx,
            kind: res.kind,
            slack_col: res.slack_col,
            alpha: res.alpha,
            orig_cap: res.cap,
            orig_weights: weights,
        },
    ));
    Some(())
}

type MachineTypeKey = (usize, usize, Vec<AllowedJob>, Vec<ScaledResource>);

struct FixedOverflowScan {
    base_min_offset: Rat128,
    fixed_val: Vec<Option<Rat128>>,
    fixed_vars: Vec<(usize, Rat128)>,
    all_fixed_exact: bool,
    var_used: Vec<bool>,
    row_used: Vec<bool>,
    overflows: Vec<ParsedResourceRow>,
    ov_machine: Vec<usize>,
    col_machine: Vec<Option<usize>>,
    n_machines: usize,
}

fn scan_fixed_and_overflows(prob: &MipProblem, min_sign: f64) -> Option<FixedOverflowScan> {
    let (n_vars, n_rows) = (prob.num_vars(), prob.num_rows());
    let mut base_min_offset = Rat128::from_f64_exact(min_sign * prob.obj_offset)?;
    let (mut fixed_val, mut fixed_vars, mut all_fixed_exact, mut var_used) =
        (vec![None; n_vars], Vec::new(), true, vec![false; n_vars]);
    for (j, var) in prob.vars.iter().enumerate() {
        if is_fixed_var(var) {
            if let (Some(v), Some(c)) = (
                Rat128::from_f64_exact(var.lb),
                Rat128::from_f64_exact(min_sign * var.obj),
            ) {
                base_min_offset = base_min_offset.checked_add(c.checked_mul(v)?)?;
                fixed_val[j] = Some(v);
                fixed_vars.push((j, v));
                var_used[j] = true;
            } else {
                all_fixed_exact = false;
            }
        }
    }
    let (mut col_deg, mut work) = (vec![0usize; n_vars], n_vars as u64);
    for row in prob.rows.iter().filter(|r| r.sense != RowSense::Free) {
        for (&c, &v) in row.cols.iter().zip(&row.vals) {
            work += 1;
            col_deg[c.as_usize()] += usize::from(v != 0.0 && fixed_val[c.as_usize()].is_none());
        }
    }
    crate::work::add(work);
    let (mut row_used, mut overflows) = (vec![false; n_rows], Vec::new());
    for (r_idx, used) in row_used.iter_mut().enumerate() {
        if prob.rows[r_idx].sense != RowSense::Free
            && let Some(ov) =
                try_parse_resource_row(prob, r_idx, Some(&col_deg), &fixed_val, min_sign, true)
        {
            *used = true;
            if let Some(sc) = ov.slack_col {
                var_used[sc] = true;
            }
            overflows.push(ov);
        }
    }
    (!overflows.is_empty()).then_some(())?;
    let (mut parent, mut first_ov): (Vec<usize>, Vec<Option<usize>>) =
        ((0..overflows.len()).collect(), vec![None; n_vars]);
    for (idx, ov) in overflows.iter().enumerate() {
        for &(col, _) in &ov.terms {
            if let Some(prev) = first_ov[col].replace(idx) {
                let (ra, rb) = (uf_find(&mut parent, prev), uf_find(&mut parent, idx));
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut root_map: BTreeMap<usize, usize> = BTreeMap::new();
    let ov_machine: Vec<usize> = (0..overflows.len())
        .map(|idx| {
            let next = root_map.len();
            *root_map.entry(uf_find(&mut parent, idx)).or_insert(next)
        })
        .collect();
    let n_machines = root_map.len();
    (1..=MAX_MACHINES).contains(&n_machines).then_some(())?;
    let mut col_machine = vec![None; n_vars];
    for (idx, ov) in overflows.iter().enumerate() {
        for &(col, _) in &ov.terms {
            col_machine[col] = Some(ov_machine[idx]);
        }
    }
    Some(FixedOverflowScan {
        base_min_offset,
        fixed_val,
        fixed_vars,
        all_fixed_exact,
        var_used,
        row_used,
        overflows,
        ov_machine,
        col_machine,
        n_machines,
    })
}

fn collect_jobs_and_drafts(
    prob: &MipProblem,
    scan: &mut FixedOverflowScan,
    min_sign: f64,
) -> Option<(Vec<AssignmentJob>, Vec<MachineDraft>)> {
    let (mut jobs, mut col_job, mut seen_m) = (
        Vec::new(),
        vec![None; prob.num_vars()],
        vec![u32::MAX; scan.n_machines],
    );
    for (r_idx, used) in scan.row_used.iter_mut().enumerate() {
        if *used || prob.rows[r_idx].sense == RowSense::Free {
            continue;
        }
        let Some((sense, cols)) = try_parse_job_row(prob, r_idx, &scan.fixed_val) else {
            continue;
        };
        let tag = r_idx as u32;
        if cols.iter().all(|&col| {
            scan.col_machine[col].is_some_and(|mid| {
                let ok = seen_m[mid] != tag && col_job[col].is_none();
                seen_m[mid] = tag;
                ok
            })
        }) {
            (jobs.len() < MAX_JOBS).then_some(())?;
            let job_idx = jobs.len();
            *used = true;
            for &col in &cols {
                col_job[col] = Some(job_idx);
            }
            jobs.push(AssignmentJob {
                job_idx,
                row_idx: r_idx,
                sense,
            });
        }
    }
    (jobs.len() >= 2).then_some(())?;
    let mut drafts: Vec<MachineDraft> = (0..scan.n_machines)
        .map(|_| MachineDraft {
            min_card: 0,
            max_card: usize::MAX,
            job_to_col: BTreeMap::new(),
            resources: Vec::new(),
        })
        .collect();
    for (col, (&m_opt, &j_opt)) in scan.col_machine.iter().zip(&col_job).enumerate() {
        if let Some(mid) = m_opt {
            drafts[mid]
                .job_to_col
                .insert(j_opt?, col)
                .is_none()
                .then_some(())?;
            scan.var_used[col] = true;
        }
    }
    for d in &mut drafts {
        d.max_card = d.job_to_col.len();
    }
    for (ov_idx, ov) in std::mem::take(&mut scan.overflows).into_iter().enumerate() {
        push_parsed_resource(&mut drafts[scan.ov_machine[ov_idx]], &col_job, ov)?;
    }
    for (r_idx, used) in scan.row_used.iter_mut().enumerate() {
        if *used || prob.rows[r_idx].sense == RowSense::Free {
            continue;
        }
        let owner = prob.rows[r_idx]
            .cols
            .iter()
            .zip(&prob.rows[r_idx].vals)
            .filter(|&(&c, &v)| v != 0.0 && scan.fixed_val[c.as_usize()].is_none())
            .try_fold(None, |acc, (&c, _)| {
                let col = c.as_usize();
                let (mid, _) = (scan.col_machine[col]?, col_job[col]?);
                acc.is_none_or(|p| p == mid).then_some(Some(mid))
            })
            .flatten();
        let Some(mid) = owner else {
            continue;
        };
        if let Some((mn, mx)) = try_parse_machine_card_row(
            &prob.rows[r_idx],
            &scan.fixed_val,
            drafts[mid].job_to_col.len(),
        ) {
            drafts[mid].min_card = drafts[mid].min_card.max(mn.unwrap_or(0));
            drafts[mid].max_card = drafts[mid].max_card.min(mx.unwrap_or(usize::MAX));
            *used = true;
        } else if let Some(hard) =
            try_parse_resource_row(prob, r_idx, None, &scan.fixed_val, min_sign, false)
        {
            push_parsed_resource(&mut drafts[mid], &col_job, hard)?;
            *used = true;
        }
    }
    Some((jobs, drafts))
}

fn check_model_coverage(prob: &MipProblem, scan: &FixedOverflowScan) -> ModelCoverage {
    let all_rows_covered = scan.row_used.iter().enumerate().all(|(r_idx, &u)| {
        let row = &prob.rows[r_idx];
        u || row.sense == RowSense::Free
            || row
                .cols
                .iter()
                .zip(&row.vals)
                .try_fold(Rat128::ZERO, |sum, (&c, &v)| {
                    if v == 0.0 {
                        Some(sum)
                    } else {
                        sum.checked_add(
                            Rat128::from_f64_exact(v)?
                                .checked_mul(scan.fixed_val[c.as_usize()]?)?,
                        )
                    }
                })
                .is_some_and(|sum| {
                    (!row.lhs.is_finite()
                        || Rat128::from_f64_exact(row.lhs).is_some_and(|l| sum >= l))
                        && (!row.rhs.is_finite()
                            || Rat128::from_f64_exact(row.rhs).is_some_and(|r| sum <= r))
                })
    });
    if scan.all_fixed_exact && scan.var_used.iter().all(|&u| u) && all_rows_covered {
        ModelCoverage::Complete
    } else {
        ModelCoverage::Partial
    }
}

fn build_machine_types(
    prob: &MipProblem,
    drafts: Vec<MachineDraft>,
    num_jobs: usize,
    min_sign: f64,
) -> Option<Vec<MachineType>> {
    let mut grouped: BTreeMap<MachineTypeKey, Vec<PhysicalMachine>> = BTreeMap::new();
    for (m_idx, mut draft) in drafts.into_iter().enumerate() {
        let n_allowed = draft.job_to_col.len();
        if n_allowed == 0
            || draft.min_card > draft.max_card
            || draft.min_card > n_allowed
            || !(1..=MAX_RESOURCES_PER_MACHINE).contains(&draft.resources.len())
        {
            return None;
        }
        let mut job_cols = vec![None; num_jobs];
        let allowed_jobs = draft
            .job_to_col
            .iter()
            .map(|(&j, &col)| {
                job_cols[j] = Some(col);
                Some(AllowedJob {
                    job_idx: j,
                    direct_cost: Rat128::from_f64_exact(min_sign * prob.vars[col].obj)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        draft.resources.sort_by(|a, b| a.0.cmp(&b.0));
        let (scaled, phys): (Vec<_>, Vec<_>) = draft.resources.into_iter().unzip();
        grouped
            .entry((
                draft.min_card,
                draft.max_card.min(n_allowed),
                allowed_jobs,
                scaled,
            ))
            .or_default()
            .push(PhysicalMachine {
                machine_idx: m_idx,
                job_cols,
                resources: phys,
            });
    }
    Some(
        grouped
            .into_iter()
            .enumerate()
            .map(
                |(type_id, ((min_card, max_card, allowed_jobs, resources), physical_machines))| {
                    MachineType {
                        type_id,
                        multiplicity: physical_machines.len(),
                        min_card,
                        max_card,
                        allowed_jobs,
                        resources,
                        physical_machines,
                    }
                },
            )
            .collect(),
    )
}

#[must_use]
pub fn detect_assignment_structure(prob: &MipProblem) -> Option<AssignmentModel> {
    if !passes_cheap_screen(prob) {
        return None;
    }
    let min_sign = obj_min_sign(prob.obj_sense);
    let mut scan = scan_fixed_and_overflows(prob, min_sign)?;
    let (jobs, drafts) = collect_jobs_and_drafts(prob, &mut scan, min_sign)?;
    let coverage = check_model_coverage(prob, &scan);
    let machine_types = build_machine_types(prob, drafts, jobs.len(), min_sign)?;
    Some(AssignmentModel {
        coverage,
        num_vars: prob.num_vars(),
        num_rows: prob.num_rows(),
        base_min_offset: scan.base_min_offset,
        fixed_vars: scan.fixed_vars,
        jobs,
        machine_types,
        num_physical_machines: scan.n_machines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;

    fn tiny_assignment_mip(sense: ObjSense, extra_side_row: bool) -> MipProblem {
        let sign = obj_min_sign(sense);
        let mut vars = Vec::new();
        for m in 0..2u32 {
            for j in 0..3u32 {
                vars.push(Variable {
                    name: format!("x_{m}_{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: sign * f64::from(j + 1) * 0.5,
                });
            }
        }
        for m in 0..2u32 {
            vars.push(Variable {
                name: format!("s_{m}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: sign * 2.0,
            });
        }
        let mut rows = Vec::new();
        for j in 0..3u32 {
            rows.push(ConstraintRow {
                name: format!("job_{j}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(j), ColIdx(3 + j)],
                vals: vec![1.0, 1.0],
            });
        }
        for m in 0..2u32 {
            rows.push(ConstraintRow {
                name: format!("ov_{m}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 4.5,
                cols: vec![
                    ColIdx(m * 3),
                    ColIdx(m * 3 + 1),
                    ColIdx(m * 3 + 2),
                    ColIdx(6 + m),
                ],
                vals: vec![2.5, 3.0, 1.5, -1.0],
            });
            rows.push(ConstraintRow {
                name: format!("card_{m}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(m * 3), ColIdx(m * 3 + 1), ColIdx(m * 3 + 2)],
                vals: vec![1.0, 1.0, 1.0],
            });
        }
        if extra_side_row {
            rows.push(ConstraintRow {
                name: "side".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(4)],
                vals: vec![1.0, 1.0],
            });
        }
        MipProblem::new("tiny_assign".into(), "obj".into(), sense, 1.25, vars, rows)
    }

    #[test]
    fn detects_complete_and_partial_models_across_senses() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let complete = tiny_assignment_mip(sense, false);
            assert!(passes_cheap_screen(&complete));
            let model = detect_assignment_structure(&complete);
            assert!(model.is_some());
            if let Some(m) = model {
                assert_eq!(m.coverage, ModelCoverage::Complete);
                assert_eq!(m.jobs.len(), 3);
                assert_eq!(m.num_physical_machines, 2);
                assert_eq!(m.machine_types.len(), 1);
                assert_eq!(m.machine_types[0].multiplicity, 2);
                assert_eq!(m.machine_types[0].min_card, 1);
                assert_eq!(m.machine_types[0].resources.len(), 1);
                assert_eq!(m.machine_types[0].resources[0].cap, 9);
                assert_eq!(m.machine_types[0].resources[0].weights, vec![5, 6, 3]);
                assert_eq!(m.machine_types[0].resources[0].scaled_penalty, Rat128::ONE);
            }
            let pmodel = detect_assignment_structure(&tiny_assignment_mip(sense, true));
            assert!(pmodel.is_some_and(|m| m.coverage == ModelCoverage::Partial));
        }
    }

    #[test]
    fn cheap_screen_rejects_unrelated_knapsack() {
        let vars: Vec<Variable> = (0..6u32)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -f64::from(j + 1),
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "cap".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 5.0,
            cols: (0..6u32).map(ColIdx).collect(),
            vals: vec![2.0; 6],
        }];
        let prob = MipProblem::new(
            "knap".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        assert!(!passes_cheap_screen(&prob));
        assert!(detect_assignment_structure(&prob).is_none());
    }
}
