//! Exact IEEE-754 floating-point expansion arithmetic (Shewchuk `Grow-Expansion` + `Compress`)
//! for zero-tolerance certification of near-equality presolve conditions.
//!
//! Every finite `f64` is an exact dyadic rational. Using Knuth's error-free `two_sum` and FMA
//! `two_prod`, sums of products `sum_i a_i * b_i` are represented without rounding error,
//! preventing catastrophic cancellation (e.g. `1e9 - 1e9 + 5e-4`) from being absorbed by a
//! relative tolerance.

/// Knuth's error-free transformation: `s + err == a + b` exactly in `R`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virt = s - a;
    let a_virt = s - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;
    (s, a_round + b_round)
}

/// FMA error-free transformation: `p + err == a * b` exactly in `R`.
/// Returns `None` on non-finite values or near-subnormal products where FMA error can underflow.
#[inline]
fn two_prod(a: f64, b: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some((0.0, 0.0));
    }
    let p = a * b;
    if !p.is_finite() || p.abs() < 1e-290 {
        return None;
    }
    let err = a.mul_add(b, -p);
    err.is_finite().then_some((p, err))
}

/// Non-overlapping IEEE-754 floating-point expansion representing an exact real sum.
pub(super) struct ExactExpansion {
    terms: Vec<f64>,
    overflowed: bool,
}

impl ExactExpansion {
    pub(super) fn new() -> Self {
        Self {
            terms: Vec::with_capacity(8),
            overflowed: false,
        }
    }

    pub(super) fn add(&mut self, b: f64) {
        if self.overflowed || b == 0.0 {
            return;
        }
        if !b.is_finite() {
            self.overflowed = true;
            return;
        }
        let mut q = b;
        let mut write = 0usize;
        for i in 0..self.terms.len() {
            let e = self.terms[i];
            let (q_new, h) = two_sum(q, e);
            if !q_new.is_finite() || !h.is_finite() {
                self.overflowed = true;
                return;
            }
            q = q_new;
            if h != 0.0 {
                self.terms[write] = h;
                write += 1;
            }
        }
        self.terms.truncate(write);
        if q != 0.0 {
            self.terms.push(q);
        }
        if self.terms.len() > 16 {
            self.compress();
        }
    }

    pub(super) fn add_prod(&mut self, a: f64, b: f64) {
        if self.overflowed {
            return;
        }
        match two_prod(a, b) {
            Some((p, err)) => {
                self.add(p);
                self.add(err);
            }
            None => self.overflowed = true,
        }
    }

    /// Shewchuk `Compress` (two-pass exact compression) preserving exact value and producing a
    /// strongly non-overlapping expansion ordered by increasing magnitude.
    pub(super) fn compress(&mut self) {
        if self.overflowed || self.terms.len() <= 1 {
            return;
        }
        let n = self.terms.len();
        let mut bottom = n - 1;
        let mut q = self.terms[bottom];
        for i in (0..n - 1).rev() {
            let (q_new, h) = two_sum(q, self.terms[i]);
            if !q_new.is_finite() || !h.is_finite() {
                self.overflowed = true;
                return;
            }
            if h == 0.0 {
                q = q_new;
            } else {
                self.terms[bottom] = q_new;
                bottom -= 1;
                q = h;
            }
        }
        self.terms[bottom] = q;

        let mut top = 0usize;
        for i in (bottom + 1)..n {
            let (q_new, h) = two_sum(self.terms[i], q);
            if !q_new.is_finite() || !h.is_finite() {
                self.overflowed = true;
                return;
            }
            if h != 0.0 {
                self.terms[top] = h;
                top += 1;
            }
            q = q_new;
        }
        self.terms[top] = q;
        self.terms.truncate(top + 1);
        if self.terms.len() == 1 && self.terms[0] == 0.0 {
            self.terms.clear();
        }
    }

    /// Returns the exact mathematical sign: `Some(-1)` if `< 0`, `Some(0)` if `== 0`,
    /// `Some(1)` if `> 0`, or `None` if overflow/underflow occurred.
    pub(super) fn exact_sign(&mut self) -> Option<i8> {
        self.compress();
        if self.overflowed {
            return None;
        }
        for &t in self.terms.iter().rev() {
            if t > 0.0 {
                return Some(1);
            }
            if t < 0.0 {
                return Some(-1);
            }
        }
        Some(0)
    }

    /// Returns the most significant component (faithful approximation within 1 ULP of exact sum),
    /// or `None` if overflow/underflow occurred.
    pub(super) fn approx_f64(&mut self) -> Option<f64> {
        self.compress();
        if self.overflowed {
            return None;
        }
        Some(self.terms.last().copied().unwrap_or(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::ExactExpansion;

    #[test]
    fn exact_expansion_rejects_massive_cancellation_hidden_residual() {
        let mut exp = ExactExpansion::new();
        exp.add(1e9);
        exp.add(-1e9);
        exp.add(0.0005);
        assert_eq!(exp.exact_sign(), Some(1));

        let mut extreme = ExactExpansion::new();
        extreme.add(1e15);
        extreme.add(1e-15);
        extreme.add(-1e15);
        assert_eq!(extreme.exact_sign(), Some(1));
        let val = extreme.approx_f64().unwrap_or(f64::NAN);
        assert!((val - 1e-15).abs() <= 1e-30);
    }

    #[test]
    fn exact_expansion_certifies_exact_zero_vub_cancellation() {
        let mut exp = ExactExpansion::new();
        for _ in 0..1000 {
            exp.add_prod(1.0, 1.0);
        }
        exp.add_prod(-1000.0, 1.0);
        assert_eq!(exp.exact_sign(), Some(0));
    }

    #[test]
    fn exact_expansion_preserves_fma_product_error_terms() {
        // (1 + 2^-30) * (1 - 2^-30) - 1 = -2^-60 < 0 (invisible in naive f64 multiplication!)
        let a = 1.0 + 2.0_f64.powi(-30);
        let b = 1.0 - 2.0_f64.powi(-30);
        let mut exp = ExactExpansion::new();
        exp.add_prod(a, b);
        exp.add(-1.0);
        assert_eq!(exp.exact_sign(), Some(-1));
    }
}
