//! Certified exact GCD objective-lattice detection, rescaling, and dual-bound rounding.
//!
//! Uses bit-exact IEEE-754 dyadic decomposition (`|c_j| = m_j * 2^{e_j}` with odd `m_j`)
//! and `u128` GCD arithmetic with zero approximate tolerance. Rejects non-exact coefficients
//! (such as near-integers on large/unbounded domains) and continuous objective terms.

use crate::paranoia::DebugSolution;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::SearchOutput;
use crate::search::heuristics::verify_original_solution;
use crate::solve::Solution;
use crate::stats::{SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::types::VerifiedOutcome;

const MIN_LATTICE_STEP: f64 = 1e-6;
const MAX_LATTICE_STEP: f64 = 1e9;
const MAX_SCALED_COEFF: u128 = 1_000_000_000_000;
const MIN_DYADIC_EXP: i32 = -20;
const MAX_EXP_SPAN: i32 = 60;

/// Certified exact lattice `{ offset + step * z | z in Z }` for canonical minimization objectives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjLattice {
    /// Strictly positive exact GCD step `g > 0`.
    pub step: f64,
    /// Constant objective offset in canonical minimization space (`-obj_offset` for Maximize).
    pub offset: f64,
}

/// Detects an exact GCD objective lattice for `problem` using bit-exact IEEE-754 dyadic arithmetic.
///
/// Returns `None` if any nonzero objective variable is continuous, any coefficient is non-finite,
/// all objective coefficients are zero, or no bit-exact lattice with `1e-6 <= step <= 1e9` and
/// scaled integer coefficients `|k_j| <= 1e12` exists.
#[must_use]
pub fn detect_exact_obj_lattice(problem: &MipProblem) -> Option<ObjLattice> {
    if !problem.obj_offset.is_finite() {
        return None;
    }
    let mut terms: Vec<(f64, u64, i32)> = Vec::new();
    let mut e_min = i32::MAX;
    let mut e_max = i32::MIN;

    for var in &problem.vars {
        let c = var.obj;
        if c == 0.0 {
            continue;
        }
        if !c.is_finite() || !matches!(var.var_type, VarType::Binary | VarType::Integer) {
            return None;
        }
        let (odd_m, exp) = exact_dyadic_parts(c)?;
        e_min = e_min.min(exp);
        e_max = e_max.max(exp);
        terms.push((c, odd_m, exp));
    }

    if terms.is_empty() || e_min < MIN_DYADIC_EXP || e_max - e_min > MAX_EXP_SPAN {
        return None;
    }

    let mut gcd_val = 0_u128;
    for &(_, odd_m, exp) in &terms {
        let shift = u32::try_from(exp - e_min).ok()?;
        let scaled = u128::from(odd_m).checked_shl(shift)?;
        gcd_val = gcd_u128(gcd_val, scaled);
    }
    if gcd_val == 0 || gcd_val > (1_u128 << 53) {
        return None;
    }

    let step = (gcd_val as f64) * 2.0_f64.powi(e_min);
    if !step.is_finite() || !(MIN_LATTICE_STEP..=MAX_LATTICE_STEP).contains(&step) {
        return None;
    }

    // Bit-exact verification of every nonzero objective coefficient: `(k_j as f64) * step == c_j`.
    for &(c, odd_m, exp) in &terms {
        let shift = u32::try_from(exp - e_min).ok()?;
        let scaled = u128::from(odd_m).checked_shl(shift)?;
        let k_abs = scaled / gcd_val;
        if k_abs > MAX_SCALED_COEFF {
            return None;
        }
        let k_signed = if c < 0.0 {
            -(k_abs as i64)
        } else {
            k_abs as i64
        };
        if ((k_signed as f64) * step).to_bits() != c.to_bits() {
            return None;
        }
    }

    let raw_offset = to_min_val(problem.obj_sense, problem.obj_offset);
    let offset = if raw_offset == 0.0 { 0.0 } else { raw_offset };
    Some(ObjLattice { step, offset })
}

/// Safely rounds up a minimization lower bound to the certified objective lattice.
#[must_use]
pub fn round_min_dual_to_lattice(min_dual: f64, lattice: Option<ObjLattice>) -> f64 {
    let Some(lat) = lattice else {
        return min_dual;
    };
    if !min_dual.is_finite() || !lat.step.is_finite() || lat.step <= 0.0 || !lat.offset.is_finite()
    {
        return min_dual;
    }
    let shifted = (min_dual - lat.offset) / lat.step;
    if !shifted.is_finite() || shifted.abs() >= 1e14 {
        return min_dual;
    }
    let eps = (1e-5_f64 * (1.0 + shifted.abs())).min(0.1);
    let rounded = lat.offset + (shifted - eps).ceil() * lat.step;
    if rounded.is_finite() && rounded > min_dual {
        rounded
    } else {
        min_dual
    }
}

/// Checks whether a verified incumbent and certified dual bound match at the exact lattice point
/// (without letting relative gap tolerances span a lattice step under large objective offsets).
#[must_use]
pub fn certified_lattice_optimal(
    inc_min_obj: f64,
    cert_min_dual: f64,
    lattice: Option<ObjLattice>,
) -> bool {
    if !inc_min_obj.is_finite() || !cert_min_dual.is_finite() {
        return false;
    }
    let scale = 1.0_f64.max(inc_min_obj.abs()).max(cert_min_dual.abs());
    match lattice {
        Some(lat) if lat.step.is_finite() && lat.step > 0.0 => {
            if 1024.0 * f64::EPSILON * scale >= 0.25 * lat.step {
                return false;
            }
            let tol = 1e-9_f64.max(1e-11 * scale).min(0.1 * lat.step);
            inc_min_obj - cert_min_dual <= tol
        }
        _ => {
            let tol = 1e-9_f64.max(1e-12 * scale);
            inc_min_obj - cert_min_dual <= tol
        }
    }
}

pub(crate) fn obj_gap_closed_for_model(
    inc_min_obj: f64,
    dual_min_bound: f64,
    lattice: Option<ObjLattice>,
    min_offset: f64,
) -> bool {
    if lattice.is_some() {
        certified_lattice_optimal(inc_min_obj, dual_min_bound, lattice)
    } else {
        crate::types::min_obj_gap_closed_with_offset(inc_min_obj, dual_min_bound, min_offset)
    }
}

/// Objective-rescaled copies of `(orig, reduced)` so non-unit lattices gain exact unit integrality
/// throughout B&B (root cuts, strong branching, dual cutoff, and node pruning).
#[derive(Debug, Clone)]
pub(crate) struct ScaledSearchModels {
    pub(crate) scaled_orig: MipProblem,
    pub(crate) scaled_reduced: MipProblem,
    pub(crate) step: f64,
    pub(crate) orig_offset: f64,
}

impl ScaledSearchModels {
    /// Builds exact unit-integral scaled models when `reduced` has a certified non-unit lattice
    /// (or non-integer offset with exact integer coefficients) and `orig` scales without drift.
    pub(crate) fn try_build(orig: &MipProblem, reduced: &MipProblem) -> Option<Self> {
        let lat = detect_exact_obj_lattice(reduced)?;
        let step = lat.step;
        let offset_non_int = (reduced.obj_offset - reduced.obj_offset.round()).abs() > 1e-9;
        let offset_distorts_gap =
            reduced.obj_offset.abs() * crate::types::REL_GAP_TOL >= 0.01 * step;
        if (step - 1.0).abs() == 0.0 && !offset_non_int && !offset_distorts_gap {
            return None;
        }
        let off_red = reduced.obj_offset;
        if !orig.obj_offset.is_finite() || !off_red.is_finite() || off_red.abs() > 1e9 {
            return None;
        }
        let scaled_orig_offset = (orig.obj_offset - off_red) / step;
        if !scaled_orig_offset.is_finite() || scaled_orig_offset.abs() > 1e9 {
            return None;
        }

        // Verify `orig` objective scales cleanly with bounded total numerical drift <= 1e-9.
        let mut total_err = 0.0_f64;
        let mut orig_vars = orig.vars.clone();
        for v in &mut orig_vars {
            if v.obj == 0.0 {
                continue;
            }
            let sc = v.obj / step;
            if !sc.is_finite() || sc.abs() > 1e12 {
                return None;
            }
            let err = (sc * step - v.obj).abs() / step;
            if err > 0.0 {
                if !v.lb.is_finite() || !v.ub.is_finite() {
                    return None;
                }
                total_err += err * v.lb.abs().max(v.ub.abs());
                if !total_err.is_finite() || total_err > 1e-9 {
                    return None;
                }
            }
            v.obj = sc;
        }

        let mut red_vars = reduced.vars.clone();
        for v in &mut red_vars {
            if v.obj == 0.0 {
                continue;
            }
            let k = (v.obj / step).round();
            if (k * step).to_bits() != v.obj.to_bits() {
                return None;
            }
            v.obj = k;
        }

        let scaled_orig = MipProblem::new(
            orig.name.clone(),
            orig.obj_name.clone(),
            orig.obj_sense,
            scaled_orig_offset,
            orig_vars,
            orig.rows.clone(),
        )
        .with_indicators(orig.indicators.clone());
        let scaled_reduced = MipProblem::new(
            reduced.name.clone(),
            reduced.obj_name.clone(),
            reduced.obj_sense,
            0.0,
            red_vars,
            reduced.rows.clone(),
        );
        Some(Self {
            scaled_orig,
            scaled_reduced,
            step,
            orig_offset: off_red,
        })
    }

    pub(crate) fn unscale_val(&self, v: f64) -> f64 {
        v * self.step + self.orig_offset
    }

    pub(crate) fn unscale_trace(&self, trace: &mut [TraceEvent]) {
        for ev in trace {
            match ev {
                TraceEvent::RootBound { dual_bound, .. }
                | TraceEvent::DualBound { dual_bound, .. } => {
                    *dual_bound = self.unscale_val(*dual_bound);
                }
                TraceEvent::Incumbent { primal_bound, .. } => {
                    *primal_bound = self.unscale_val(*primal_bound);
                }
                TraceEvent::Heartbeat {
                    primal_bound,
                    dual_bound,
                    ..
                } => {
                    if let Some(p) = primal_bound {
                        *p = self.unscale_val(*p);
                    }
                    if let Some(d) = dual_bound {
                        *d = self.unscale_val(*d);
                    }
                }
                TraceEvent::Start { .. } | TraceEvent::Finish { .. } => {}
            }
        }
    }

    pub(crate) fn unscale_telemetry(&self, telemetry: &mut SubsystemTelemetry) {
        if let Some(v) = &mut telemetry.root_lp_bound {
            *v = self.unscale_val(*v);
        }
        if let Some(v) = &mut telemetry.search.root_bound_before_cuts {
            *v = self.unscale_val(*v);
        }
        if let Some(v) = &mut telemetry.search.root_bound_after_cuts {
            *v = self.unscale_val(*v);
        }
        for cut in telemetry.cuts_by_family.values_mut() {
            cut.bound_gain *= self.step;
        }
        for rec in &mut telemetry.heur_calls {
            if let Some(v) = &mut rec.primal_before {
                *v = self.unscale_val(*v);
            }
            if let Some(v) = &mut rec.primal_after {
                *v = self.unscale_val(*v);
            }
            if let Some(v) = &mut rec.dual_bound {
                *v = self.unscale_val(*v);
            }
        }
    }
}

/// Finalizes a `SearchOutput` into a `VerifiedOutcome`, unscaling any active objective lattice
/// and applying certified lattice dual-bound rounding.
pub(crate) fn finalize_search_outcome(
    problem: &MipProblem,
    reduced: &MipProblem,
    scaled: Option<&ScaledSearchModels>,
    out: &mut SearchOutput,
    fallback_dual: Option<f64>,
    debug_sol: Option<&DebugSolution>,
    enable_lattice: bool,
) -> VerifiedOutcome {
    if let Some(sc) = scaled {
        sc.unscale_trace(&mut out.trace);
        sc.unscale_telemetry(&mut out.telemetry);
    }

    let solution = out.solution.take().and_then(|values| {
        let obj_value = verify_original_solution(problem, &values)?;
        Some(Solution { obj_value, values })
    });
    let primal_bound = solution.as_ref().map(|s| s.obj_value);

    let raw_dual = out
        .dual_bound
        .map(|d| scaled.map_or(d, |sc| sc.unscale_val(d)))
        .or(fallback_dual);

    let lattice = if enable_lattice {
        detect_exact_obj_lattice(reduced)
    } else {
        None
    };
    let dual_bound = raw_dual.map(|d| {
        let min_d = round_min_dual_to_lattice(to_min_val(problem.obj_sense, d), lattice);
        if let Some(dbg) = debug_sol {
            dbg.check_min_dual(problem, min_d, "obj_lattice_final_dual");
        }
        from_min_val(problem.obj_sense, min_d)
    });

    let mut status = out.status;
    if status == SolveStatus::Optimal && solution.is_none() {
        status = SolveStatus::Unknown;
    }
    let min_offset = to_min_val(problem.obj_sense, reduced.obj_offset);
    if matches!(
        status,
        SolveStatus::TimeLimit
            | SolveStatus::NodeLimit
            | SolveStatus::IterationLimit
            | SolveStatus::WorkLimit
            | SolveStatus::Interrupted
    ) && let (Some(p), Some(d)) = (primal_bound, dual_bound)
        && obj_gap_closed_for_model(
            to_min_val(problem.obj_sense, p),
            to_min_val(problem.obj_sense, d),
            lattice,
            min_offset,
        )
    {
        status = SolveStatus::Optimal;
    }

    VerifiedOutcome::new(
        problem.obj_sense,
        status,
        primal_bound,
        dual_bound,
        solution,
    )
}

pub(crate) const fn to_min_val(sense: ObjSense, orig_val: f64) -> f64 {
    match sense {
        ObjSense::Minimize => orig_val,
        ObjSense::Maximize => -orig_val,
    }
}

pub(crate) const fn from_min_val(sense: ObjSense, min_val: f64) -> f64 {
    match sense {
        ObjSense::Minimize => min_val,
        ObjSense::Maximize => -min_val,
    }
}

/// Computes a finite variable-box dual bound for `problem` using explicit bounds `(lb, ub)`.
pub(crate) fn compute_box_dual_bound(problem: &MipProblem, lb: &[f64], ub: &[f64]) -> Option<f64> {
    let mut bound = problem.obj_offset;
    for (idx, var) in problem.vars.iter().enumerate() {
        let c = var.obj;
        if c == 0.0 {
            continue;
        }
        let contrib = match problem.obj_sense {
            ObjSense::Minimize => {
                if c > 0.0 {
                    c * lb[idx]
                } else {
                    c * ub[idx]
                }
            }
            ObjSense::Maximize => {
                if c > 0.0 {
                    c * ub[idx]
                } else {
                    c * lb[idx]
                }
            }
        };
        if !contrib.is_finite() {
            return None;
        }
        bound += contrib;
    }
    Some(bound)
}

fn exact_dyadic_parts(val: f64) -> Option<(u64, i32)> {
    let a = val.abs();
    if !a.is_finite() || a == 0.0 {
        return None;
    }
    let bits = a.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if raw_exp == 0 || raw_exp == 0x7ff {
        return None;
    }
    let mantissa = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let tz = mantissa.trailing_zeros().cast_signed();
    let odd_m = mantissa >> tz;
    let exp = raw_exp - 1023 - 52 + tz;
    Some((odd_m, exp))
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
