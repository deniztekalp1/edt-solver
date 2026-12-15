//! Exact outward-rounded Neumaier-Shcherbina safe dual bounding on unscaled LP data.

/// Inputs for exact Neumaier-Shcherbina safe dual bounding on an unscaled LP matrix.
pub(crate) struct SafeDualInput<'a> {
    pub(crate) min_obj_offset: f64,
    pub(crate) obj: &'a [f64],
    pub(crate) col_lb: &'a [f64],
    pub(crate) col_ub: &'a [f64],
    pub(crate) row_lhs: &'a [f64],
    pub(crate) row_rhs: &'a [f64],
    pub(crate) col_starts: &'a [usize],
    pub(crate) col_rows: &'a [usize],
    pub(crate) col_vals: &'a [f64],
}

#[inline]
pub(crate) fn add_directed(a: f64, b: f64, up: bool) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    let diff = sum - a;
    let err = (a - (sum - diff)) + (b - diff);
    if up {
        if !err.is_finite() || err > 0.0 {
            sum.next_up()
        } else {
            sum
        }
    } else if !err.is_finite() || err < 0.0 {
        sum.next_down()
    } else {
        sum
    }
}

#[inline]
pub(crate) fn term_bound_down(coeff: f64, lb: f64, ub: f64) -> Option<f64> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    if !coeff.is_finite() {
        return None;
    }
    let b = if coeff > 0.0 {
        lb
    } else if coeff < 0.0 {
        ub
    } else {
        return Some(0.0);
    };
    if !b.is_finite() {
        return None;
    }
    if b == 0.0 {
        return Some(0.0);
    }
    let p = coeff * b;
    if !p.is_finite() {
        return None;
    }
    let e = coeff.mul_add(b, -p);
    let out = if p.abs() >= NORM_THRESHOLD && e >= 0.0 {
        p
    } else {
        p.next_down()
    };
    out.is_finite().then_some(out)
}

/// Clamps an unscaled row dual to exact dual feasibility on one-sided/free rows.
/// Non-finite inputs are preserved verbatim so safe dual bounding rejects them.
#[inline]
pub(crate) fn clamp_row_dual(y: f64, lhs: f64, rhs: f64) -> f64 {
    if !y.is_finite() {
        return y;
    }
    match (lhs.is_finite(), rhs.is_finite()) {
        (false, false) => 0.0,
        (false, true) => y.min(0.0),
        (true, false) => y.max(0.0),
        (true, true) => y,
    }
}

/// Computes `c_j - sum_k a_{i_k, j} * y_{i_k}` via error-free `TwoProd` + `TwoSum` accumulation,
/// returning `(point_estimate, d_lo, d_hi)` where `d_lo <= exact_rc <= d_hi`.
fn compute_reduced_cost_interval(
    obj_j: f64,
    col_rows: &[usize],
    col_vals: &[f64],
    row_duals: &[f64],
) -> Option<(f64, f64, f64)> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    let (mut sum, mut comp_lo, mut comp_hi) = (obj_j.is_finite().then_some(obj_j)?, 0.0, 0.0);
    for (&r, &a) in col_rows.iter().zip(col_vals.iter()) {
        let y = row_duals[r];
        if !a.is_finite() || !y.is_finite() {
            return None;
        }
        if a == 0.0 || y == 0.0 {
            continue;
        }
        let p = (-a) * y;
        let e_p = (-a).mul_add(y, -p);
        let s = sum + p;
        let v = s - sum;
        let e_s = (sum - (s - v)) + (p - v);
        if !p.is_finite() || !e_p.is_finite() || !s.is_finite() || !e_s.is_finite() {
            return None;
        }
        let (ep_lo, ep_hi) = if p.abs() >= NORM_THRESHOLD {
            (e_p, e_p)
        } else {
            (e_p.next_down(), e_p.next_up())
        };
        sum = s;
        comp_lo = add_directed(add_directed(comp_lo, ep_lo, false), e_s, false);
        comp_hi = add_directed(add_directed(comp_hi, ep_hi, true), e_s, true);
        if !comp_lo.is_finite() || !comp_hi.is_finite() {
            return None;
        }
    }
    let (d_lo, d_hi) = (
        add_directed(sum, comp_lo, false),
        add_directed(sum, comp_hi, true),
    );
    (d_lo.is_finite() && d_hi.is_finite()).then_some((
        sum + f64::midpoint(comp_lo, comp_hi),
        d_lo,
        d_hi,
    ))
}

/// Computes exact unscaled reduced costs and a Neumaier-Shcherbina safe dual lower bound
/// (in minimization canonical form) from already-clamped `row_duals`.
pub(crate) fn compute_unscaled_rc_and_safe_dual(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
) -> (Vec<f64>, Option<f64>) {
    let mut reduced_costs = vec![0.0_f64; input.obj.len()];
    let mut bound = want_safe_bound
        .then_some(input.min_obj_offset)
        .filter(|v| v.is_finite());
    for j in 0..input.obj.len() {
        let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
        if let Some((mid, d_lo, d_hi)) = compute_reduced_cost_interval(
            input.obj[j],
            &input.col_rows[s..e],
            &input.col_vals[s..e],
            row_duals,
        ) {
            reduced_costs[j] = mid;
            bound = bound.and_then(|b| {
                let lo = term_bound_down(d_lo, input.col_lb[j], input.col_ub[j])?;
                let hi = term_bound_down(d_hi, input.col_lb[j], input.col_ub[j])?;
                let next = add_directed(b, lo.min(hi), false);
                next.is_finite().then_some(next)
            });
        } else {
            let dot: f64 = (s..e)
                .map(|p| input.col_vals[p] * row_duals[input.col_rows[p]])
                .sum();
            reduced_costs[j] = input.obj[j] - dot;
            bound = None;
        }
    }
    for i in 0..input.row_lhs.len() {
        bound = bound.and_then(|b| {
            let t = term_bound_down(row_duals[i], input.row_lhs[i], input.row_rhs[i])?;
            let next = add_directed(b, t, false);
            next.is_finite().then_some(next)
        });
    }
    (reduced_costs, bound.filter(|v| v.is_finite()))
}

/// Computes an exact Neumaier-Shcherbina safe dual lower bound (in minimization canonical form).
pub(crate) fn compute_safe_dual_bound(
    min_obj_offset: f64,
    col_bounds: (&[f64], &[f64]),
    row_bounds: (&[f64], &[f64]),
    row_duals: &[f64],
    reduced_costs: &[f64],
) -> Option<f64> {
    let mut b = min_obj_offset.is_finite().then_some(min_obj_offset)?;
    for ((&c, &l), &u) in reduced_costs.iter().zip(col_bounds.0).zip(col_bounds.1) {
        b = add_directed(b, term_bound_down(c, l, u)?, false);
    }
    for ((&y, &l), &u) in row_duals.iter().zip(row_bounds.0).zip(row_bounds.1) {
        b = add_directed(b, term_bound_down(y, l, u)?, false);
    }
    b.is_finite().then_some(b)
}

/// Shifts `B^T dy` slightly toward interior dual feasibility on basic columns with a one-sided
/// infinite bound (`ub = +inf` or `lb = -inf`) so tiny BTRAN rounding residuals (`-1e-16`) do not
/// force `compute_unscaled_rc_and_safe_dual` to return `None`. Every candidate dual vector is
/// still certified strictly by `compute_unscaled_rc_and_safe_dual`.
pub(crate) fn try_shifted_safe_dual(
    input: &SafeDualInput<'_>,
    base_duals: &[f64],
    base_rc: &[f64],
    basic_vars: &[usize],
    scales: (&[f64], &[f64]),
    mut btran_dense: impl FnMut(&mut [f64]),
) -> Option<f64> {
    let m = base_duals.len();
    let n = input.obj.len();
    let (col_scale, row_scale) = scales;
    if m == 0
        || !basic_vars
            .iter()
            .any(|&v| v < n && (input.col_lb[v].is_finite() ^ input.col_ub[v].is_finite()))
    {
        return None;
    }

    let mut dy = vec![0.0_f64; m];
    let mut shifted_duals = vec![0.0_f64; m];
    for eps in [1e-10_f64, 1e-7_f64] {
        dy.fill(0.0);
        let mut any_rhs = false;
        for (p, &v) in basic_vars.iter().enumerate() {
            if v >= n {
                continue;
            }
            let scale_mag = eps * (1.0 + input.obj[v].abs());
            let max_shift = 1e-4 * (1.0 + input.obj[v].abs());
            if input.col_lb[v].is_finite()
                && !input.col_ub[v].is_finite()
                && base_rc[v] <= scale_mag
            {
                let shift = scale_mag.max((-base_rc[v]).max(0.0) * 4.0);
                if shift <= max_shift {
                    dy[p] = -shift * col_scale[v];
                    any_rhs = true;
                }
            } else if !input.col_lb[v].is_finite()
                && input.col_ub[v].is_finite()
                && base_rc[v] >= -scale_mag
            {
                let shift = scale_mag.max(base_rc[v].max(0.0) * 4.0);
                if shift <= max_shift {
                    dy[p] = shift * col_scale[v];
                    any_rhs = true;
                }
            }
        }
        if !any_rhs {
            return None;
        }
        btran_dense(&mut dy);
        for i in 0..m {
            shifted_duals[i] = clamp_row_dual(
                base_duals[i] + dy[i] * row_scale[i],
                input.row_lhs[i],
                input.row_rhs[i],
            );
        }
        if let (_, Some(b)) = compute_unscaled_rc_and_safe_dual(input, &shifted_duals, true) {
            return Some(b);
        }
    }
    None
}
