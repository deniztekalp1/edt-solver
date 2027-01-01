use std::cmp::Ordering;
use std::fmt;

const DECIMAL_DENS: [i128; 7] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000];
const MIN_EXACT_DYADIC_EXP: i32 = -20;
const MAX_CF_ITERS: usize = 64;

/// Exact normalized rational number `num / den` with `den > 0` and `gcd(|num|, den) == 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rat128 {
    num: i128,
    den: i128,
}

impl Rat128 {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    #[inline]
    #[must_use]
    pub const fn num(self) -> i128 {
        self.num
    }

    #[inline]
    #[must_use]
    pub const fn den(self) -> i128 {
        self.den
    }

    #[inline]
    #[must_use]
    pub const fn from_i64(v: i64) -> Self {
        Self {
            num: v as i128,
            den: 1,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_i128(v: i128) -> Self {
        Self { num: v, den: 1 }
    }

    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    #[inline]
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.num > 0
    }

    #[inline]
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.num < 0
    }

    #[must_use]
    pub fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if num == 0 {
            return Some(Self::ZERO);
        }
        let (n, d) = if den < 0 {
            (num.checked_neg()?, den.checked_neg()?)
        } else {
            (num, den)
        };
        let g = gcd_u128(n.unsigned_abs(), d.unsigned_abs());
        let g_i = i128::try_from(g).ok()?;
        Some(Self {
            num: n / g_i,
            den: d / g_i,
        })
    }

    #[must_use]
    pub fn checked_neg(self) -> Option<Self> {
        Some(Self {
            num: self.num.checked_neg()?,
            den: self.den,
        })
    }

    #[must_use]
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        if self.num == 0 {
            return Some(rhs);
        }
        if rhs.num == 0 {
            return Some(self);
        }
        let g = i128::try_from(gcd_u128(self.den as u128, rhs.den as u128)).ok()?;
        let d1 = self.den / g;
        let d2 = rhs.den / g;
        let num = self
            .num
            .checked_mul(d2)?
            .checked_add(rhs.num.checked_mul(d1)?)?;
        let den = self.den.checked_mul(d2)?;
        Self::new(num, den)
    }

    #[must_use]
    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return Some(self);
        }
        if self.num == 0 {
            return rhs.checked_neg();
        }
        let g = i128::try_from(gcd_u128(self.den as u128, rhs.den as u128)).ok()?;
        let d1 = self.den / g;
        let d2 = rhs.den / g;
        let num = self
            .num
            .checked_mul(d2)?
            .checked_sub(rhs.num.checked_mul(d1)?)?;
        let den = self.den.checked_mul(d2)?;
        Self::new(num, den)
    }

    #[must_use]
    pub fn checked_mul(self, rhs: Self) -> Option<Self> {
        if self.num == 0 || rhs.num == 0 {
            return Some(Self::ZERO);
        }
        let g1 = i128::try_from(gcd_u128(self.num.unsigned_abs(), rhs.den as u128)).ok()?;
        let g2 = i128::try_from(gcd_u128(rhs.num.unsigned_abs(), self.den as u128)).ok()?;
        let n1 = self.num / g1;
        let d2 = rhs.den / g1;
        let n2 = rhs.num / g2;
        let d1 = self.den / g2;
        Self::new(n1.checked_mul(n2)?, d1.checked_mul(d2)?)
    }

    #[must_use]
    pub fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return None;
        }
        let inv = Self::new(rhs.den, rhs.num)?;
        self.checked_mul(inv)
    }

    #[must_use]
    pub fn checked_mul_i64(self, k: i64) -> Option<Self> {
        self.checked_mul(Self::from_i64(k))
    }

    /// Converts finite `f64` to an exact `Rat128` for integers, exact decimal fractions
    /// (`den in 1..=1_000_000` with bit-exact round-trip), or exact dyadics (`e >= -20`).
    #[must_use]
    pub fn from_f64_exact(v: f64) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        if v == 0.0 {
            return Some(Self::ZERO);
        }
        let v_bits = v.to_bits();
        let max_exact_int = (1u64 << 53) as f64;
        for den in DECIMAL_DENS {
            let scaled = v * (den as f64);
            if scaled.is_finite() && scaled.abs() <= max_exact_int {
                let num = scaled.round() as i128;
                if ((num as f64) / (den as f64)).to_bits() == v_bits {
                    return Self::new(num, den);
                }
            }
        }
        let (odd_m, exp) = exact_dyadic_parts(v)?;
        if exp < MIN_EXACT_DYADIC_EXP {
            return None;
        }
        if exp >= 0 {
            let shift = u32::try_from(exp).ok()?;
            let mag = u128::from(odd_m).checked_shl(shift)?;
            let num = signed_i128_from_mag(mag, v < 0.0)?;
            Some(Self { num, den: 1 })
        } else {
            let shift = u32::try_from(-exp).ok()?;
            let den = 1_i128.checked_shl(shift)?;
            let num = signed_i128_from_mag(u128::from(odd_m), v < 0.0)?;
            Self::new(num, den)
        }
    }

    /// Approximates a finite `f64` by a rational with denominator `<= max_den` via continued fractions.
    #[must_use]
    pub fn rationalize_f64(v: f64, max_den: i128) -> Option<Self> {
        if !v.is_finite() || max_den <= 0 {
            return None;
        }
        if v == 0.0 {
            return Some(Self::ZERO);
        }
        if let Some(exact) = Self::from_f64_exact(v)
            && exact.den <= max_den
        {
            return Some(exact);
        }
        let neg = v < 0.0;
        let x_orig = v.abs();
        if x_orig >= (i128::MAX as f64) * 0.25 {
            return None;
        }
        let a0_f = x_orig.floor();
        if !a0_f.is_finite() || a0_f > (i128::MAX as f64) * 0.25 {
            return None;
        }
        let a0 = a0_f as i128;
        let mut p_prev: i128 = 1;
        let mut q_prev: i128 = 0;
        let mut p_curr: i128 = a0;
        let mut q_curr: i128 = 1;
        let mut x = x_orig;
        let mut a_f = a0_f;
        let snap_tol = 1e-14 * (1.0 + x_orig);

        for _ in 0..MAX_CF_ITERS {
            let approx = (p_curr as f64) / (q_curr as f64);
            if (approx - x_orig).abs() <= snap_tol {
                break;
            }
            let rem = x - a_f;
            if rem <= 1e-15 * (1.0 + x) {
                break;
            }
            let next_x = 1.0 / rem;
            if !next_x.is_finite() {
                break;
            }
            let next_a_f = next_x.floor();
            let next_a_opt = if next_a_f <= (max_den as f64) {
                Some(next_a_f as i128)
            } else {
                None
            };
            let next_pair = next_a_opt.and_then(|a| {
                let pn = a.checked_mul(p_curr)?.checked_add(p_prev)?;
                let qn = a.checked_mul(q_curr)?.checked_add(q_prev)?;
                (qn <= max_den).then_some((pn, qn))
            });
            if let Some((pn, qn)) = next_pair {
                p_prev = p_curr;
                q_prev = q_curr;
                p_curr = pn;
                q_curr = qn;
                x = next_x;
                a_f = next_a_f;
            } else {
                let k = (max_den - q_prev) / q_curr;
                if k > 0
                    && let (Some(ps), Some(qs)) = (
                        k.checked_mul(p_curr).and_then(|t| t.checked_add(p_prev)),
                        k.checked_mul(q_curr).and_then(|t| t.checked_add(q_prev)),
                    )
                    && qs > 0
                    && qs <= max_den
                {
                    let err_semi = ((ps as f64) / (qs as f64) - x_orig).abs();
                    let err_curr = ((p_curr as f64) / (q_curr as f64) - x_orig).abs();
                    if err_semi < err_curr {
                        p_curr = ps;
                        q_curr = qs;
                    }
                }
                break;
            }
        }
        let signed_num = if neg { p_curr.checked_neg()? } else { p_curr };
        Self::new(signed_num, q_curr)
    }

    /// Returns the greatest `f64` not exceeding `self` (guaranteed outward-rounded downward).
    #[must_use]
    pub fn to_f64_down(self) -> f64 {
        if self.num == 0 {
            return 0.0;
        }
        let mut f = (self.num as f64) / (self.den as f64);
        while cmp_f64_to_rat(f, self) == Ordering::Greater {
            f = f.next_down();
        }
        f
    }

    /// Exact rational ceiling of `self` onto `{ offset + step * k | k in Z }` for `step > 0`.
    #[must_use]
    pub fn ceil_to_lattice(self, step: Self, offset: Self) -> Option<Self> {
        if step.num <= 0 {
            return None;
        }
        let q = self.checked_sub(offset)?.checked_div(step)?;
        let mut k = q.num / q.den;
        if q.num > 0 && q.num % q.den != 0 {
            k = k.checked_add(1)?;
        }
        offset.checked_add(step.checked_mul(Self::from_i128(k))?)
    }

    #[must_use]
    pub fn ceil_i64(self) -> Option<i64> {
        let mut k = self.num / self.den;
        if self.num > 0 && self.num % self.den != 0 {
            k = k.checked_add(1)?;
        }
        i64::try_from(k).ok()
    }

    #[must_use]
    pub fn floor_i64(self) -> Option<i64> {
        let mut k = self.num / self.den;
        if self.num < 0 && self.num % self.den != 0 {
            k = k.checked_sub(1)?;
        }
        i64::try_from(k).ok()
    }
}

impl Ord for Rat128 {
    fn cmp(&self, other: &Self) -> Ordering {
        let s1 = self.num.signum();
        let s2 = other.num.signum();
        if s1 != s2 {
            return s1.cmp(&s2);
        }
        if s1 == 0 {
            return Ordering::Equal;
        }
        let lhs = mul_u128_wide(self.num.unsigned_abs(), other.den as u128);
        let rhs = mul_u128_wide(other.num.unsigned_abs(), self.den as u128);
        let mag_ord = lhs.cmp(&rhs);
        if s1 > 0 { mag_ord } else { mag_ord.reverse() }
    }
}

impl PartialOrd for Rat128 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Rat128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

#[must_use]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[must_use]
pub fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    (a / gcd_u128(a, b)).checked_mul(b)
}

fn signed_i128_from_mag(mag: u128, neg: bool) -> Option<i128> {
    if neg {
        if mag == (1_u128 << 127) {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok()?.checked_neg()
        }
    } else {
        i128::try_from(mag).ok()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct U256 {
    hi: u128,
    lo: u128,
}

const fn mul_u128_wide(a: u128, b: u128) -> U256 {
    let mask = u64::MAX as u128;
    let a_lo = a & mask;
    let a_hi = a >> 64;
    let b_lo = b & mask;
    let b_hi = b >> 64;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = (p0 >> 64) + (p1 & mask) + (p2 & mask);
    let lo = (p0 & mask) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    U256 { hi, lo }
}

fn exact_dyadic_parts(val: f64) -> Option<(u64, i32)> {
    let a = val.abs();
    if !a.is_finite() || a == 0.0 {
        return None;
    }
    let bits = a.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if raw_exp == 0x7ff {
        return None;
    }
    let (mantissa, base_exp) = if raw_exp == 0 {
        (bits & ((1_u64 << 52) - 1), -1022 - 52)
    } else {
        (
            (1_u64 << 52) | (bits & ((1_u64 << 52) - 1)),
            raw_exp - 1023 - 52,
        )
    };
    let tz = mantissa.trailing_zeros().cast_signed();
    Some((mantissa >> tz, base_exp + tz))
}

fn cmp_f64_to_rat(f: f64, r: Rat128) -> Ordering {
    if f == 0.0 {
        return 0_i128.cmp(&r.num);
    }
    let f_neg = f < 0.0;
    let r_neg = r.num < 0;
    if f_neg != r_neg {
        return if f_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let Some((odd_m, exp)) = exact_dyadic_parts(f) else {
        return if f.is_sign_negative() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    };
    let (Some(m_nz), Some(num_nz), Some(den_nz)) = (
        std::num::NonZeroU64::new(odd_m),
        std::num::NonZeroU128::new(r.num.unsigned_abs()),
        std::num::NonZeroU128::new(r.den as u128),
    ) else {
        return Ordering::Equal;
    };
    let mag_ord = cmp_dyadic_to_ratio(m_nz, exp, num_nz, den_nz);
    if f_neg { mag_ord.reverse() } else { mag_ord }
}

fn cmp_dyadic_to_ratio(
    m: std::num::NonZeroU64,
    exp: i32,
    num: std::num::NonZeroU128,
    den: std::num::NonZeroU128,
) -> Ordering {
    let prod = mul_u128_wide(u128::from(m.get()), den.get());
    let prod_bits = u256_bit_len(prod);
    let num_val = num.get();
    let num_bits = 128 - num_val.leading_zeros().cast_signed();
    let lhs_top = prod_bits + exp;
    if lhs_top != num_bits {
        return lhs_top.cmp(&num_bits);
    }
    if exp >= 0 {
        let shifted = shl_u256(prod, exp as u32);
        shifted.cmp(&U256 { hi: 0, lo: num_val })
    } else {
        let shifted_num = shl_u256(U256 { hi: 0, lo: num_val }, (-exp) as u32);
        prod.cmp(&shifted_num)
    }
}

const fn u256_bit_len(v: U256) -> i32 {
    if v.hi != 0 {
        256 - v.hi.leading_zeros().cast_signed()
    } else {
        128 - v.lo.leading_zeros().cast_signed()
    }
}

const fn shl_u256(v: U256, shift: u32) -> U256 {
    if shift == 0 {
        v
    } else if shift < 128 {
        U256 {
            hi: (v.hi << shift) | (v.lo >> (128 - shift)),
            lo: v.lo << shift,
        }
    } else {
        U256 {
            hi: v.lo << (shift - 128),
            lo: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_arithmetic_and_ordering_handle_edge_cases() {
        assert_eq!(Rat128::new(6, -9), Rat128::new(-2, 3));
        assert_eq!(Rat128::new(0, -5), Some(Rat128::ZERO));
        assert_eq!(Rat128::new(1, 0), None);

        let a = Rat128::new(1, 6).unwrap_or(Rat128::ZERO);
        let b = Rat128::new(1, 10).unwrap_or(Rat128::ZERO);
        assert_eq!(a.checked_add(b), Rat128::new(4, 15));
        assert_eq!(a.checked_sub(b), Rat128::new(1, 15));
        assert_eq!(a.checked_mul(b), Rat128::new(1, 60));
        assert_eq!(a.checked_div(b), Rat128::new(5, 3));
        assert_eq!(a.checked_div(Rat128::ZERO), None);

        let big1 = Rat128::new(1_i128 << 100, (1_i128 << 99) + 1).unwrap_or(Rat128::ZERO);
        let big2 = Rat128::new(1_i128 << 100, (1_i128 << 99) + 3).unwrap_or(Rat128::ZERO);
        assert!(big1 > big2);
        assert!(
            big2.checked_neg().unwrap_or(Rat128::ZERO) > big1.checked_neg().unwrap_or(Rat128::ZERO)
        );
    }

    #[test]
    fn from_f64_exact_and_rationalize_cover_decimals_dyadics_and_repeating() {
        assert_eq!(Rat128::from_f64_exact(0.0), Some(Rat128::ZERO));
        assert_eq!(Rat128::from_f64_exact(-0.0), Some(Rat128::ZERO));
        assert_eq!(Rat128::from_f64_exact(42.0), Some(Rat128::from_i64(42)));
        assert_eq!(Rat128::from_f64_exact(0.1), Rat128::new(1, 10));
        assert_eq!(Rat128::from_f64_exact(-0.6), Rat128::new(-3, 5));
        assert_eq!(Rat128::from_f64_exact(0.125), Rat128::new(1, 8));
        assert_eq!(Rat128::from_f64_exact(1.0 / 1024.0), Rat128::new(1, 1024));
        assert_eq!(Rat128::from_f64_exact(1.0 / 3.0), None);
        assert_eq!(Rat128::from_f64_exact(f64::NAN), None);
        assert_eq!(Rat128::from_f64_exact(f64::INFINITY), None);

        assert_eq!(Rat128::rationalize_f64(0.5, 1000), Rat128::new(1, 2));
        assert_eq!(Rat128::rationalize_f64(0.25, 1000), Rat128::new(1, 4));
        assert_eq!(Rat128::rationalize_f64(1.0 / 3.0, 1000), Rat128::new(1, 3));
        assert_eq!(
            Rat128::rationalize_f64(-2.0 / 7.0, 1000),
            Rat128::new(-2, 7)
        );
        assert_eq!(
            Rat128::rationalize_f64(0.25 + 1e-15, 1000),
            Rat128::new(1, 4)
        );
    }

    #[test]
    fn to_f64_down_never_exceeds_exact_value_and_ceil_to_lattice_is_exact() {
        for (n, d) in [
            (1_i128, 3_i128),
            (-1, 3),
            (2, 3),
            (-2, 3),
            (1_000_000_000_000_000_001, 3),
            (-1_000_000_000_000_000_001, 3),
            (1809, 4),
            (-1809, 4),
            (1, 1_000_000_000_000_000_007),
            (-1, 1_000_000_000_000_000_007),
        ] {
            let r = Rat128::new(n, d).unwrap_or(Rat128::ZERO);
            let f = r.to_f64_down();
            assert!(
                cmp_f64_to_rat(f, r) != Ordering::Greater,
                "to_f64_down({r}) = {f} exceeded exact value"
            );
            assert!(
                cmp_f64_to_rat(f.next_up(), r) == Ordering::Greater,
                "to_f64_down({r}) = {f} was not tight (next_up={})",
                f.next_up()
            );
        }

        let b = Rat128::new(1809, 4).unwrap_or(Rat128::ZERO);
        assert_eq!(
            b.ceil_to_lattice(Rat128::ONE, Rat128::ZERO),
            Some(Rat128::from_i64(453))
        );
        let neg_b = Rat128::new(-1809, 4).unwrap_or(Rat128::ZERO);
        assert_eq!(
            neg_b.ceil_to_lattice(Rat128::ONE, Rat128::ZERO),
            Some(Rat128::from_i64(-452))
        );
        let half = Rat128::new(1, 2).unwrap_or(Rat128::ONE);
        let quarter = Rat128::new(1, 4).unwrap_or(Rat128::ZERO);
        let v = Rat128::new(11, 10).unwrap_or(Rat128::ZERO);
        assert_eq!(v.ceil_to_lattice(half, quarter), Rat128::new(5, 4));
    }
}
