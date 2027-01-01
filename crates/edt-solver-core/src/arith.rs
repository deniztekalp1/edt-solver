//! Exact error-free floating-point arithmetic helpers (directed rounding and compensated sums).

/// Adds `a + b` with IEEE-754 directed rounding (`up = true` rounds toward `+inf`,
/// `up = false` rounds toward `-inf`).
#[inline]
pub(crate) fn add_directed(a: f64, b: f64, up: bool) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    let diff = sum - a;
    let err = (a - (sum - diff)) + (b - diff);
    match (
        up,
        !err.is_finite() || (if up { err > 0.0 } else { err < 0.0 }),
    ) {
        (true, true) => sum.next_up(),
        (false, true) => sum.next_down(),
        (_, false) => sum,
    }
}

/// Returns a provably valid downward-rounded lower bound on `coeff * x` for `x in [lb, ub]`.
#[inline]
pub(crate) fn term_bound_down(coeff: f64, lb: f64, ub: f64) -> Option<f64> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    if !coeff.is_finite() {
        return None;
    }
    if coeff == 0.0 {
        return Some(0.0);
    }
    let b = if coeff > 0.0 { lb } else { ub };
    if !b.is_finite() {
        return None;
    }
    if b == 0.0 {
        return Some(0.0);
    }
    let p = coeff * b;
    let out = if p.is_finite() && p.abs() >= NORM_THRESHOLD && coeff.mul_add(b, -p) >= 0.0 {
        p
    } else {
        p.next_down()
    };
    (p.is_finite() && out.is_finite()).then_some(out)
}

/// Neumaier compensated summation step, returning `false` on non-finite overflow.
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) -> bool {
    let t = *sum + term;
    if !term.is_finite() || !t.is_finite() {
        return false;
    }
    *comp += if sum.abs() >= term.abs() {
        (*sum - t) + term
    } else {
        (term - t) + *sum
    };
    *sum = t;
    comp.is_finite()
}
