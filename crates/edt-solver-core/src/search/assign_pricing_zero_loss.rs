use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{AssignmentModel, JobSense, ModelCoverage};
use crate::search::assign_pricing_dp::PricedPattern;
use crate::search::assign_pricing_master::compute_certified_lb;

/// Independently certified dual snapshot from exact column-generation pricing.
#[derive(Debug, Clone, Copy)]
pub struct CertifiedSnapshot<'a> {
    pub lb_q: Rat128,
    pub pi: &'a [Rat128],
    pub rc_stars: &'a [Rat128],
}

/// Explicit fail-closed reason why the zero-loss restricted master was skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroLossSkipReason {
    IncompleteCoverage,
    DimensionMismatch,
    InvalidDualSign,
    SnapshotInconsistent,
    ArithmeticFailure,
    NegativeLoss,
    EmptyMachineType,
    UncoveredJob,
    NoShrinkage,
    InfeasibleCostLattice,
}

/// Outcome of exact zero-loss pattern filtering against a certified snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZeroLossSelection<'a> {
    Ready {
        pools: Vec<Vec<&'a PricedPattern>>,
        retained: usize,
        total: usize,
    },
    Skipped(ZeroLossSkipReason),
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

fn validate_snapshot(
    model: &AssignmentModel,
    full_pools: &[Vec<PricedPattern>],
    snap: CertifiedSnapshot<'_>,
) -> Result<(), ZeroLossSkipReason> {
    if model.coverage != ModelCoverage::Complete {
        return Err(ZeroLossSkipReason::IncompleteCoverage);
    }
    if snap.pi.len() != model.jobs.len()
        || snap.rc_stars.len() != model.machine_types.len()
        || full_pools.len() != model.machine_types.len()
        || model.jobs.iter().any(|j| j.job_idx >= snap.pi.len())
    {
        return Err(ZeroLossSkipReason::DimensionMismatch);
    }
    if model
        .jobs
        .iter()
        .any(|j| j.sense == JobSense::Ge && snap.pi[j.job_idx].is_negative())
    {
        return Err(ZeroLossSkipReason::InvalidDualSign);
    }
    let Some(computed) = compute_certified_lb(model, snap.pi, snap.rc_stars) else {
        return Err(ZeroLossSkipReason::ArithmeticFailure);
    };
    if computed != snap.lb_q {
        return Err(ZeroLossSkipReason::SnapshotInconsistent);
    }
    Ok(())
}

fn recompute_pattern_rc(pat: &PricedPattern, pi: &[Rat128]) -> Result<Rat128, ZeroLossSkipReason> {
    let mut rc = pat.exact_cost;
    for &j in &pat.jobs {
        let Some(&pj) = pi.get(j) else {
            return Err(ZeroLossSkipReason::DimensionMismatch);
        };
        let Some(next) = rc.checked_sub(pj) else {
            return Err(ZeroLossSkipReason::ArithmeticFailure);
        };
        rc = next;
    }
    Ok(rc)
}

fn check_cost_lattice_infeasible(
    model: &AssignmentModel,
    narrow: &[Vec<&PricedPattern>],
    target_var: Rat128,
) -> Option<bool> {
    let mut offset = Rat128::ZERO;
    let mut common_den = 1u128;
    for (mt, pats) in model.machine_types.iter().zip(narrow.iter()) {
        let c0 = pats.first()?.exact_cost;
        let mult = i64::try_from(mt.multiplicity).ok()?;
        offset = offset.checked_add(c0.checked_mul_i64(mult)?)?;
        for pat in pats.iter().skip(1) {
            let diff = pat.exact_cost.checked_sub(c0)?;
            let den = u128::try_from(diff.den()).ok()?;
            common_den = lcm_u128(common_den, den)?;
        }
    }
    let delta_target = target_var.checked_sub(offset)?;
    common_den = lcm_u128(common_den, u128::try_from(delta_target.den()).ok()?)?;

    let mut step = 0u128;
    for pats in narrow {
        let c0 = pats.first()?.exact_cost;
        for pat in pats.iter().skip(1) {
            let diff = pat.exact_cost.checked_sub(c0)?;
            let den = u128::try_from(diff.den()).ok()?;
            let mag = diff.num().unsigned_abs().checked_mul(common_den / den)?;
            step = gcd_u128(step, mag);
        }
    }
    let rem_den = u128::try_from(delta_target.den()).ok()?;
    let rem = delta_target
        .num()
        .unsigned_abs()
        .checked_mul(common_den / rem_den)?;
    Some((step == 0 && rem != 0) || (step > 0 && !rem.is_multiple_of(step)))
}

/// Filters `full_pools` by exact zero Lagrangian loss against `snap` without cloning patterns.
///
/// Recomputes every pattern's exact reduced cost from `pat.exact_cost` and `snap.pi`, failing
/// closed on any snapshot inconsistency, negative loss, missing coverage, or infeasible Eq
/// cost-lattice congruence.
#[must_use]
pub fn select_zero_loss_patterns<'a>(
    model: &AssignmentModel,
    full_pools: &'a [Vec<PricedPattern>],
    snap: CertifiedSnapshot<'_>,
) -> ZeroLossSelection<'a> {
    if let Err(reason) = validate_snapshot(model, full_pools, snap) {
        return ZeroLossSelection::Skipped(reason);
    }

    let mut narrow: Vec<Vec<&'a PricedPattern>> = Vec::with_capacity(full_pools.len());
    let mut covered = vec![false; model.jobs.len()];
    let mut total = 0usize;
    let mut retained = 0usize;
    let mut all_integral = true;

    for (tid, pool) in full_pools.iter().enumerate() {
        let mut kept: Vec<&'a PricedPattern> = Vec::new();
        total += pool.len();
        for pat in pool {
            crate::work::add(1 + pat.jobs.len() as u64);
            let rc = match recompute_pattern_rc(pat, snap.pi) {
                Ok(rc) => rc,
                Err(reason) => return ZeroLossSelection::Skipped(reason),
            };
            let Some(loss) = rc.checked_sub(snap.rc_stars[tid]) else {
                return ZeroLossSelection::Skipped(ZeroLossSkipReason::ArithmeticFailure);
            };
            if loss.is_negative() {
                return ZeroLossSelection::Skipped(ZeroLossSkipReason::NegativeLoss);
            }
            if loss.is_zero() {
                kept.push(pat);
                retained += 1;
                all_integral &= pat.exact_cost.den() == 1;
                for &j in &pat.jobs {
                    covered[j] = true;
                }
            }
        }
        narrow.push(kept);
    }

    if narrow.iter().any(Vec::is_empty) {
        return ZeroLossSelection::Skipped(ZeroLossSkipReason::EmptyMachineType);
    }
    if retained >= total {
        return ZeroLossSelection::Skipped(ZeroLossSkipReason::NoShrinkage);
    }
    if !covered.iter().all(|&c| c) {
        return ZeroLossSelection::Skipped(ZeroLossSkipReason::UncoveredJob);
    }

    if model.jobs.iter().all(|j| j.sense == JobSense::Eq) {
        let Some(target_var) = snap.lb_q.checked_sub(model.base_min_offset) else {
            return ZeroLossSelection::Skipped(ZeroLossSkipReason::ArithmeticFailure);
        };
        if all_integral && target_var.den() != 1 {
            return ZeroLossSelection::Skipped(ZeroLossSkipReason::InfeasibleCostLattice);
        }
        crate::work::add(retained as u64);
        if check_cost_lattice_infeasible(model, &narrow, target_var) == Some(true) {
            return ZeroLossSelection::Skipped(ZeroLossSkipReason::InfeasibleCostLattice);
        }
    }

    ZeroLossSelection::Ready {
        pools: narrow,
        retained,
        total,
    }
}
