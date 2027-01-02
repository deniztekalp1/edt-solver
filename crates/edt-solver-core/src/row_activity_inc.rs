//! Event-driven incremental outward-rounded row activity maintenance (`min_act`/`max_act`).
//!
//! Soundness invariant maintained across every incremental update:
//! - `fin_min <= exact_sum(finite min-contributors)` and `inf_min == exact_count(non-finite min)`
//! - `fin_max >= exact_sum(finite max-contributors)` and `inf_max == exact_count(non-finite max)`
//!
//! Outward IEEE-754 directed rounding (`add_directed`, `mul_directed`, `term_bounds`) with a
//! zero-perturbation binary fast path guarantees incremental activities can never over-tighten a
//! variable bound or certify a false infeasibility while staying bit-exact on exact arithmetic.

use crate::arith::add_directed;
use crate::row_activity::{
    BOUND_TOL, INT_ROUND_TOL, RowActivity, mul_directed, row_term_span_up, term_bounds,
};

/// Maximum incremental updates before forcing an exact outward row activity refresh.
pub const INC_ACT_REFRESH_UPDATES: u16 = 64;
const CANCEL_MAG_FLOOR: f64 = 1e4;
const CANCEL_DROP_RATIO: f64 = 0.25;
const FAST_FIN_CEIL: f64 = 1e280;

/// Incrementally maintained outward-rounded row activity (`fin_min <= exact`, `fin_max >= exact`).
#[derive(Debug, Clone, Copy, Default)]
pub struct IncRowAct {
    pub fin_min: f64,
    pub fin_max: f64,
    pub inf_min: u32,
    pub inf_max: u32,
    pub updates: u16,
    pub needs_refresh: bool,
}

impl IncRowAct {
    /// Computes exact outward-rounded `(IncRowAct, max_term_span)` in a single `O(row_len)` scan.
    #[inline]
    #[must_use]
    pub fn scan_outward<const SKIP_ZERO: bool>(
        cols: &[usize],
        vals: &[f64],
        lb: &[f64],
        ub: &[f64],
    ) -> (Self, f64) {
        let mut act = Self::default();
        let mut max_span = 0.0_f64;

        for (&j, &a) in cols.iter().zip(vals.iter()) {
            if SKIP_ZERO && a == 0.0 {
                continue;
            }
            let (l, u) = (lb[j], ub[j]);
            let (b_min, b_max) = if a > 0.0 { (l, u) } else { (u, l) };
            match term_bounds(a, b_min) {
                Some((lo, _)) => {
                    if act.fin_min.is_finite() {
                        let next = add_directed(act.fin_min, lo, false);
                        act.fin_min = if next.is_finite() {
                            next
                        } else {
                            f64::NEG_INFINITY
                        };
                    }
                }
                None => act.inf_min = act.inf_min.saturating_add(1),
            }
            match term_bounds(a, b_max) {
                Some((_, hi)) => {
                    if act.fin_max.is_finite() {
                        let next = add_directed(act.fin_max, hi, true);
                        act.fin_max = if next.is_finite() {
                            next
                        } else {
                            f64::INFINITY
                        };
                    }
                }
                None => act.inf_max = act.inf_max.saturating_add(1),
            }
            if a.abs() > BOUND_TOL && max_span.is_finite() {
                max_span = max_span.max(row_term_span_up(a, l, u));
            }
        }
        (act, max_span)
    }

    #[inline]
    #[must_use]
    pub const fn as_row_activity(self) -> RowActivity {
        RowActivity {
            fin_min: self.fin_min,
            fin_max: self.fin_max,
            inf_min: self.inf_min,
            inf_max: self.inf_max,
        }
    }

    #[inline]
    #[must_use]
    pub const fn needs_exact_refresh(self) -> bool {
        self.needs_refresh || self.updates >= INC_ACT_REFRESH_UPDATES
    }

    #[inline]
    fn add_delta_checked(fin: &mut f64, delta: f64, up: bool, needs_refresh: &mut bool) {
        if !fin.is_finite() || !delta.is_finite() {
            *fin = if up { f64::INFINITY } else { f64::NEG_INFINITY };
            *needs_refresh = true;
            return;
        }
        let old_fin = *fin;
        let next = add_directed(old_fin, delta, up);
        if !next.is_finite() {
            *fin = if up { f64::INFINITY } else { f64::NEG_INFINITY };
            *needs_refresh = true;
            return;
        }
        let mag = old_fin.abs().max(delta.abs());
        if mag > CANCEL_MAG_FLOOR && next.abs() < CANCEL_DROP_RATIO * mag {
            *needs_refresh = true;
        }
        *fin = next;
    }

    /// Applies an incremental bound transition `old_b -> new_b` on one side (`is_lower`) for a
    /// nonzero coefficient `a`. Preserves `fin_min <= exact_min`, `fin_max >= exact_max`, and exact
    /// `inf_min`/`inf_max`. Returns `true` if `min_act` was affected, `false` if `max_act`.
    #[inline]
    pub fn apply_bound_delta(&mut self, a: f64, is_lower: bool, old_b: f64, new_b: f64) -> bool {
        let affects_min = (a > 0.0) == is_lower;
        if a == 0.0 || old_b.to_bits() == new_b.to_bits() {
            return affects_min;
        }
        let up = !affects_min;
        let fin = if affects_min {
            &mut self.fin_min
        } else {
            &mut self.fin_max
        };
        let raw_db = new_b - old_b;
        let raw_delta = a * raw_db;
        if raw_delta.abs() < FAST_FIN_CEIL && (*fin + raw_delta).abs() < FAST_FIN_CEIL {
            let delta = if raw_db.to_bits() == 1.0_f64.to_bits() && (old_b == 0.0 || new_b == 0.0) {
                Some(a)
            } else if raw_db.to_bits() == (-1.0_f64).to_bits() && (old_b == 0.0 || new_b == 0.0) {
                Some(-a)
            } else {
                let db = add_directed(new_b, -old_b, (a > 0.0) == up);
                mul_directed(a, db, up)
            };
            if let Some(d) = delta {
                Self::add_delta_checked(fin, d, up, &mut self.needs_refresh);
                self.updates = self.updates.saturating_add(1);
                return affects_min;
            }
        }
        self.apply_bound_delta_slow(a, old_b, new_b, affects_min)
    }

    #[cold]
    fn apply_bound_delta_slow(
        &mut self,
        a: f64,
        old_b: f64,
        new_b: f64,
        affects_min: bool,
    ) -> bool {
        let up = !affects_min;
        let (fin, inf) = if affects_min {
            (&mut self.fin_min, &mut self.inf_min)
        } else {
            (&mut self.fin_max, &mut self.inf_max)
        };
        match (term_bounds(a, old_b), term_bounds(a, new_b)) {
            (None, None) => {}
            (None, Some((new_lo, new_hi))) => {
                *inf = inf.saturating_sub(1);
                let term = if up { new_hi } else { new_lo };
                Self::add_delta_checked(fin, term, up, &mut self.needs_refresh);
                self.updates = self.updates.saturating_add(1);
            }
            (Some((old_lo, old_hi)), None) => {
                *inf = inf.saturating_add(1);
                let old_sub = if up { old_lo } else { old_hi };
                Self::add_delta_checked(fin, -old_sub, up, &mut self.needs_refresh);
                self.updates = self.updates.saturating_add(1);
            }
            (Some((old_lo, old_hi)), Some((new_lo, new_hi))) => {
                let delta = if up {
                    add_directed(new_hi, -old_lo, true)
                } else {
                    add_directed(new_lo, -old_hi, false)
                };
                Self::add_delta_checked(fin, delta, up, &mut self.needs_refresh);
                self.updates = self.updates.saturating_add(1);
            }
        }
        affects_min
    }

    /// Returns `true` if the affected side (`rhs` when `check_rhs`, else `lhs`) can violate or
    /// tighten any variable bound given conservative upper bound `max_span` on `max_j |a_j|(u_j-l_j)`.
    #[inline]
    #[must_use]
    pub fn side_can_trigger(
        self,
        check_rhs: bool,
        lhs: f64,
        rhs: f64,
        max_span: f64,
        feas_tol: f64,
    ) -> bool {
        if check_rhs {
            if !rhs.is_finite() || self.inf_min >= 2 {
                return false;
            }
            if self.inf_min == 1 || self.needs_exact_refresh() || !self.fin_min.is_finite() {
                return true;
            }
            if self.fin_min > rhs + feas_tol {
                return true;
            }
            if self.inf_max == 0 && self.fin_max <= rhs - INT_ROUND_TOL * (1.0 + rhs.abs()) {
                return false;
            }
            if !max_span.is_finite() {
                return true;
            }
            (rhs - self.fin_min) <= max_span + 1e-6 * (1.0 + rhs.abs() + max_span)
        } else {
            if !lhs.is_finite() || self.inf_max >= 2 {
                return false;
            }
            if self.inf_max == 1 || self.needs_exact_refresh() || !self.fin_max.is_finite() {
                return true;
            }
            if self.fin_max < lhs - feas_tol {
                return true;
            }
            if self.inf_min == 0 && self.fin_min >= lhs + INT_ROUND_TOL * (1.0 + lhs.abs()) {
                return false;
            }
            if !max_span.is_finite() {
                return true;
            }
            (self.fin_max - lhs) <= max_span + 1e-6 * (1.0 + lhs.abs() + max_span)
        }
    }

    /// Returns `(check_rhs, check_lhs)` incorporating `max_span` slack filtering.
    #[inline]
    #[must_use]
    pub fn sides_can_tighten_with_span(self, lhs: f64, rhs: f64, max_span: f64) -> (bool, bool) {
        let check_rhs = rhs.is_finite()
            && (self.inf_min == 1
                || (self.inf_min == 0
                    && self.fin_min.is_finite()
                    && (self.inf_max > 0
                        || self.fin_max > rhs - INT_ROUND_TOL * (1.0 + rhs.abs()))
                    && (!max_span.is_finite()
                        || (rhs - self.fin_min)
                            <= max_span + 1e-6 * (1.0 + rhs.abs() + max_span))));
        let check_lhs = lhs.is_finite()
            && (self.inf_max == 1
                || (self.inf_max == 0
                    && self.fin_max.is_finite()
                    && (self.inf_min > 0
                        || self.fin_min < lhs + INT_ROUND_TOL * (1.0 + lhs.abs()))
                    && (!max_span.is_finite()
                        || (self.fin_max - lhs)
                            <= max_span + 1e-6 * (1.0 + lhs.abs() + max_span))));
        (check_rhs, check_lhs)
    }

    /// Returns `true` only when incremental drift sits on the razor's edge of infeasibility
    /// (between `0.5 * feas_tol` and `feas_tol`), avoiding spurious rescans on merely tight rows.
    #[inline]
    #[must_use]
    pub fn near_boundary_drift(self, lhs: f64, rhs: f64, feas_tol: f64) -> bool {
        if self.updates == 0 {
            return false;
        }
        let half = 0.5 * feas_tol;
        let near_rhs = rhs.is_finite()
            && self.inf_min == 0
            && self.fin_min <= rhs + feas_tol
            && self.fin_min > rhs + half;
        let near_lhs = lhs.is_finite()
            && self.inf_max == 0
            && self.fin_max >= lhs - feas_tol
            && self.fin_max < lhs - half;
        near_rhs || near_lhs
    }

    /// Asserts (used in paranoia mode and tests) that `self` soundly encloses exact row activities:
    /// `self.inf_min == exact.inf_min`, `self.inf_max == exact.inf_max`,
    /// `self.fin_min <= exact_min_hi`, and `self.fin_max >= exact_max_lo`.
    ///
    /// # Panics
    ///
    /// Panics if the incremental activity violates exact infinity counts or outward bounds.
    pub fn assert_sound_against<const SKIP_ZERO: bool>(
        self,
        cols: &[usize],
        vals: &[f64],
        lb: &[f64],
        ub: &[f64],
        ctx: &str,
    ) {
        let (mut min_hi, mut max_lo) = (0.0_f64, 0.0_f64);
        let (mut inf_min, mut inf_max) = (0u32, 0u32);
        for (&j, &a) in cols.iter().zip(vals.iter()) {
            if SKIP_ZERO && a == 0.0 {
                continue;
            }
            let (b_min, b_max) = if a > 0.0 {
                (lb[j], ub[j])
            } else {
                (ub[j], lb[j])
            };
            match term_bounds(a, b_min) {
                Some((_, hi)) => {
                    if min_hi.is_finite() {
                        let next = add_directed(min_hi, hi, true);
                        min_hi = if next.is_finite() {
                            next
                        } else {
                            f64::INFINITY
                        };
                    }
                }
                None => inf_min = inf_min.saturating_add(1),
            }
            match term_bounds(a, b_max) {
                Some((lo, _)) => {
                    if max_lo.is_finite() {
                        let next = add_directed(max_lo, lo, false);
                        max_lo = if next.is_finite() {
                            next
                        } else {
                            f64::NEG_INFINITY
                        };
                    }
                }
                None => inf_max = inf_max.saturating_add(1),
            }
        }
        assert_eq!(
            self.inf_min, inf_min,
            "PARANOIA({ctx}): inc inf_min {} != exact {inf_min}",
            self.inf_min
        );
        assert_eq!(
            self.inf_max, inf_max,
            "PARANOIA({ctx}): inc inf_max {} != exact {inf_max}",
            self.inf_max
        );
        assert!(
            self.fin_min <= min_hi,
            "PARANOIA({ctx}): inc fin_min {} > exact upper bound {min_hi}",
            self.fin_min
        );
        assert!(
            self.fin_max >= max_lo,
            "PARANOIA({ctx}): inc fin_max {} < exact lower bound {max_lo}",
            self.fin_max
        );
    }
}

/// Precomputed per-column bound transition `(old_b -> new_b)` hoisted outside row update loops.
#[derive(Debug, Clone, Copy)]
pub struct ColBoundDelta {
    old_b: f64,
    new_b: f64,
    db_lo: f64,
    db_hi: f64,
    fast_finite: bool,
    unit_sign: i8,
}

impl ColBoundDelta {
    /// Precomputes exact outward-rounded `[db_lo, db_hi]` enclosing `new_b - old_b` once per column.
    #[inline]
    #[must_use]
    pub fn new(old_b: f64, new_b: f64) -> Self {
        if old_b.is_finite() && new_b.is_finite() {
            let sum = new_b - old_b;
            if sum.is_finite() && sum.abs() < FAST_FIN_CEIL {
                let diff = sum - new_b;
                let err = (new_b - (sum - diff)) + ((-old_b) - diff);
                if err.is_finite() {
                    let db_lo = if err < 0.0 { sum.next_down() } else { sum };
                    let db_hi = if err > 0.0 { sum.next_up() } else { sum };
                    let unit_sign = if db_lo.to_bits() == 1.0_f64.to_bits()
                        && db_hi.to_bits() == 1.0_f64.to_bits()
                    {
                        1
                    } else if db_lo.to_bits() == (-1.0_f64).to_bits()
                        && db_hi.to_bits() == (-1.0_f64).to_bits()
                    {
                        -1
                    } else {
                        0
                    };
                    return Self {
                        old_b,
                        new_b,
                        db_lo,
                        db_hi,
                        fast_finite: true,
                        unit_sign,
                    };
                }
            }
        }
        Self {
            old_b,
            new_b,
            db_lo: 0.0,
            db_hi: 0.0,
            fast_finite: false,
            unit_sign: 0,
        }
    }
}

/// Compact 32-byte mutable per-row incremental activity slot (two slots per 64B cache line).
#[derive(Debug, Clone, Copy, Default)]
pub struct RowActSlot {
    pub fin_min: f64,
    pub fin_max: f64,
    pub inf_min: u32,
    pub inf_max: u32,
    pub stamp: u32,
    pub updates: u16,
    pub flags: u16,
}

const FLAG_NEEDS_REFRESH: u16 = 1;
const FLAG_PROPAGATABLE: u16 = 2;
const _: () = assert!(size_of::<RowActSlot>() == 32);

impl RowActSlot {
    #[inline]
    #[must_use]
    pub const fn from_act(act: IncRowAct, stamp: u32, propagatable: bool) -> Self {
        let mut flags = 0u16;
        if act.needs_refresh {
            flags |= FLAG_NEEDS_REFRESH;
        }
        if propagatable {
            flags |= FLAG_PROPAGATABLE;
        }
        Self {
            fin_min: act.fin_min,
            fin_max: act.fin_max,
            inf_min: act.inf_min,
            inf_max: act.inf_max,
            stamp,
            updates: act.updates,
            flags,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_propagatable(self) -> bool {
        (self.flags & FLAG_PROPAGATABLE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn to_act(self) -> IncRowAct {
        IncRowAct {
            fin_min: self.fin_min,
            fin_max: self.fin_max,
            inf_min: self.inf_min,
            inf_max: self.inf_max,
            updates: self.updates,
            needs_refresh: (self.flags & FLAG_NEEDS_REFRESH) != 0,
        }
    }

    #[inline]
    pub fn store_act(&mut self, act: IncRowAct) {
        self.fin_min = act.fin_min;
        self.fin_max = act.fin_max;
        self.inf_min = act.inf_min;
        self.inf_max = act.inf_max;
        self.updates = act.updates;
        if act.needs_refresh {
            self.flags |= FLAG_NEEDS_REFRESH;
        } else {
            self.flags &= !FLAG_NEEDS_REFRESH;
        }
    }

    #[inline]
    pub fn apply_col_delta(&mut self, a: f64, is_lower: bool, cd: ColBoundDelta) -> bool {
        let affects_min = (a > 0.0) == is_lower;
        if a == 0.0 {
            return affects_min;
        }
        let up = !affects_min;
        if cd.fast_finite {
            let delta = if cd.unit_sign != 0 {
                Some(if cd.unit_sign > 0 { a } else { -a })
            } else if a.to_bits() == 1.0_f64.to_bits() {
                Some(if up { cd.db_hi } else { cd.db_lo })
            } else if a.to_bits() == (-1.0_f64).to_bits() {
                Some(if up { -cd.db_lo } else { -cd.db_hi })
            } else {
                let db = if (a > 0.0) == up { cd.db_hi } else { cd.db_lo };
                mul_directed(a, db, up)
            };
            if let Some(d) = delta {
                let fin = if affects_min {
                    &mut self.fin_min
                } else {
                    &mut self.fin_max
                };
                let old_fin = *fin;
                if d.abs() < FAST_FIN_CEIL && old_fin.abs() < FAST_FIN_CEIL {
                    let sum = old_fin + d;
                    let diff = sum - old_fin;
                    let err = (old_fin - (sum - diff)) + (d - diff);
                    let next = if up {
                        if err > 0.0 { sum.next_up() } else { sum }
                    } else if err < 0.0 {
                        sum.next_down()
                    } else {
                        sum
                    };
                    let mag = old_fin.abs().max(d.abs());
                    if mag > CANCEL_MAG_FLOOR && next.abs() < CANCEL_DROP_RATIO * mag {
                        self.flags |= FLAG_NEEDS_REFRESH;
                    }
                    *fin = next;
                    self.updates = self.updates.saturating_add(1);
                    return affects_min;
                }
            }
        }
        self.apply_bound_delta_slow(a, cd.old_b, cd.new_b, affects_min)
    }

    #[cold]
    fn apply_bound_delta_slow(
        &mut self,
        a: f64,
        old_b: f64,
        new_b: f64,
        affects_min: bool,
    ) -> bool {
        let mut act = self.to_act();
        let _ = act.apply_bound_delta_slow(a, old_b, new_b, affects_min);
        self.store_act(act);
        affects_min
    }

    #[inline]
    pub fn apply_bound_delta(&mut self, a: f64, is_lower: bool, old_b: f64, new_b: f64) -> bool {
        self.apply_col_delta(a, is_lower, ColBoundDelta::new(old_b, new_b))
    }
}

/// Read-only per-row metadata (`max_span`, `lhs`, `rhs`) shared without copying on cold rows.
#[derive(Debug, Clone, Copy)]
pub struct RowActMeta {
    pub max_span: f64,
    pub lhs: f64,
    pub rhs: f64,
}

impl Default for RowActMeta {
    fn default() -> Self {
        Self {
            max_span: f64::INFINITY,
            lhs: f64::NEG_INFINITY,
            rhs: f64::INFINITY,
        }
    }
}

/// Precomputed root-level incremental row activities for an `(LpProblem, root_lb, root_ub)` pair.
#[derive(Debug, Clone)]
pub struct RowActBaseline {
    pub slots: Vec<RowActSlot>,
    pub meta: Vec<RowActMeta>,
    lb_snap: Vec<f64>,
    ub_snap: Vec<f64>,
    version: u64,
}

impl RowActBaseline {
    /// Builds a fresh baseline for all rows where `include_row(r)` is true.
    #[must_use]
    pub fn build(
        row_bounds: (&[f64], &[f64]),
        csr: (&[usize], &[usize], &[f64]),
        col_bounds: (&[f64], &[f64]),
        include_row: impl Fn(usize) -> bool,
    ) -> Self {
        let (row_lhs, row_rhs) = row_bounds;
        let (row_starts, row_cols, row_vals) = csr;
        let (lb, ub) = col_bounds;
        let num_rows = row_lhs.len();
        let mut slots = vec![RowActSlot::default(); num_rows];
        let mut meta = vec![RowActMeta::default(); num_rows];
        for r in 0..num_rows {
            if include_row(r) {
                let (s, e) = (row_starts[r], row_starts[r + 1]);
                let (act, max_span) =
                    IncRowAct::scan_outward::<false>(&row_cols[s..e], &row_vals[s..e], lb, ub);
                slots[r] = RowActSlot::from_act(act, 0, true);
                meta[r] = RowActMeta {
                    max_span,
                    lhs: row_lhs[r],
                    rhs: row_rhs[r],
                };
            }
        }
        Self {
            slots,
            meta,
            lb_snap: lb.to_vec(),
            ub_snap: ub.to_vec(),
            version: 1,
        }
    }

    #[inline]
    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }

    #[inline]
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub fn root_bound(&self, col: usize, is_lower: bool) -> f64 {
        if is_lower {
            self.lb_snap[col]
        } else {
            self.ub_snap[col]
        }
    }

    #[inline]
    #[must_use]
    pub fn matches_bounds(&self, lb: &[f64], ub: &[f64]) -> bool {
        self.lb_snap.len() == lb.len()
            && self.ub_snap.len() == ub.len()
            && self
                .lb_snap
                .iter()
                .zip(lb)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self
                .ub_snap
                .iter()
                .zip(ub)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Incrementally updates the baseline to match new `(lb, ub)` (or rebuilds if many columns
    /// changed). Returns `true` if any bound changed.
    pub fn sync_bounds(
        &mut self,
        row_bounds: (&[f64], &[f64]),
        csc: (&[usize], &[usize], &[f64]),
        csr: (&[usize], &[usize], &[f64]),
        col_bounds: (&[f64], &[f64]),
        include_row: impl Fn(usize) -> bool,
    ) -> bool {
        let (col_starts, col_rows, col_vals) = csc;
        let (row_starts, row_cols, row_vals) = csr;
        let (lb, ub) = col_bounds;
        let num_rows = row_bounds.0.len();
        if self.slots.len() != num_rows || self.lb_snap.len() != lb.len() {
            let next_ver = self.version.saturating_add(1);
            *self = Self::build(row_bounds, csr, col_bounds, include_row);
            self.version = next_ver;
            return true;
        }
        let max_inc_cols = (lb.len() / 8).max(32);
        let mut changed_sides: Vec<(usize, bool, f64, f64)> = Vec::new();
        for j in 0..lb.len() {
            if self.lb_snap[j].to_bits() != lb[j].to_bits() {
                changed_sides.push((j, true, self.lb_snap[j], lb[j]));
            }
            if self.ub_snap[j].to_bits() != ub[j].to_bits() {
                changed_sides.push((j, false, self.ub_snap[j], ub[j]));
            }
            if changed_sides.len() > max_inc_cols {
                let next_ver = self.version.saturating_add(1);
                *self = Self::build(row_bounds, csr, col_bounds, include_row);
                self.version = next_ver;
                return true;
            }
        }
        if changed_sides.is_empty() {
            return false;
        }
        for &(j, is_lower, old_b, new_b) in &changed_sides {
            if is_lower {
                self.lb_snap[j] = new_b;
            } else {
                self.ub_snap[j] = new_b;
            }
            let widened = if is_lower {
                new_b < old_b || !new_b.is_finite()
            } else {
                new_b > old_b || !new_b.is_finite()
            };
            for pos in col_starts[j]..col_starts[j + 1] {
                let r = col_rows[pos];
                let slot = &mut self.slots[r];
                if !slot.is_propagatable() {
                    continue;
                }
                let a = col_vals[pos];
                let _ = slot.apply_bound_delta(a, is_lower, old_b, new_b);
                if widened && a.abs() > BOUND_TOL && self.meta[r].max_span.is_finite() {
                    self.meta[r].max_span =
                        self.meta[r].max_span.max(row_term_span_up(a, lb[j], ub[j]));
                }
            }
        }
        for (r, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_propagatable() && slot.to_act().needs_exact_refresh() {
                let (s, e) = (row_starts[r], row_starts[r + 1]);
                let (act, span) =
                    IncRowAct::scan_outward::<false>(&row_cols[s..e], &row_vals[s..e], lb, ub);
                slot.store_act(act);
                self.meta[r].max_span = span;
            }
        }
        self.version = self.version.saturating_add(1);
        true
    }
}

/// Reusable O(1)-reset stamped copy-on-write row activity workspace for FBBT (32B hot slots).
#[derive(Debug, Clone)]
pub struct RowActState {
    pub cur: Vec<RowActSlot>,
    pub cur_spans: Vec<f64>,
    pub stamp: u32,
    pub base: Vec<RowActSlot>,
    pub base_meta: Vec<RowActMeta>,
    pub node_stamp: u32,
}

impl RowActState {
    #[must_use]
    pub fn new(num_rows: usize) -> Self {
        Self {
            cur: vec![RowActSlot::default(); num_rows],
            cur_spans: vec![f64::INFINITY; num_rows],
            stamp: 0,
            base: Vec::new(),
            base_meta: Vec::new(),
            node_stamp: 0,
        }
    }

    pub fn resize(&mut self, num_rows: usize) {
        if self.cur.len() != num_rows {
            self.cur.resize(num_rows, RowActSlot::default());
            self.cur_spans.resize(num_rows, f64::INFINITY);
            for s in &mut self.cur {
                s.stamp = 0;
            }
            self.stamp = 0;
        }
        if !self.base.is_empty() && self.base.len() != num_rows {
            self.base.resize(num_rows, RowActSlot::default());
            self.base_meta.resize(num_rows, RowActMeta::default());
            for s in &mut self.base {
                s.stamp = 0;
            }
            self.node_stamp = 0;
        }
    }

    #[inline]
    pub fn reset_cur(&mut self, num_rows: usize) {
        self.resize(num_rows);
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            for s in &mut self.cur {
                s.stamp = 0;
            }
            self.stamp = 1;
        }
    }

    #[inline]
    pub fn reset_node_base(&mut self, num_rows: usize) {
        self.resize(num_rows);
        if self.base.len() != num_rows {
            self.base.resize(num_rows, RowActSlot::default());
            self.base_meta.resize(num_rows, RowActMeta::default());
        }
        self.node_stamp = self.node_stamp.wrapping_add(1);
        if self.node_stamp == 0 {
            for s in &mut self.base {
                s.stamp = 0;
            }
            self.node_stamp = 1;
        }
    }

    #[inline]
    #[must_use]
    pub fn has_cur(&self, r: usize) -> bool {
        self.cur[r].stamp == self.stamp
    }

    #[inline]
    pub fn set_cur(&mut self, r: usize, act: IncRowAct, max_span: f64) {
        self.cur[r] = RowActSlot::from_act(act, self.stamp, true);
        self.cur_spans[r] = max_span;
    }

    #[inline]
    #[must_use]
    pub fn has_node_base(&self, r: usize) -> bool {
        self.base.get(r).is_some_and(|s| s.stamp == self.node_stamp) && self.node_stamp != 0
    }

    #[inline]
    pub fn set_node_base(&mut self, r: usize, act: IncRowAct, max_span: f64, lhs: f64, rhs: f64) {
        self.base[r] = RowActSlot::from_act(act, self.node_stamp, true);
        self.base_meta[r] = RowActMeta { max_span, lhs, rhs };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_infinite_transitions_and_reversals_stay_sound_and_exact() {
        let cols = [0usize, 1, 2];
        let vals = [2.5, -3.0, 4.0];
        let mut lb = [f64::NEG_INFINITY, 0.0, 1.0];
        let mut ub = [5.0, f64::INFINITY, 3.0];

        let (mut act, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);
        assert_eq!(act.inf_min, 2);
        assert_eq!(act.inf_max, 0);
        act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "init");

        let old = std::mem::replace(&mut lb[0], -2.0);
        assert!(act.apply_bound_delta(vals[0], true, old, lb[0]));
        assert_eq!(act.inf_min, 1);
        act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "x0_fin");

        let old = std::mem::replace(&mut ub[1], 4.0);
        assert!(act.apply_bound_delta(vals[1], false, old, ub[1]));
        assert_eq!(act.inf_min, 0);
        act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "x1_fin");

        let old = std::mem::replace(&mut ub[2], f64::INFINITY);
        assert!(!act.apply_bound_delta(vals[2], false, old, ub[2]));
        assert_eq!(act.inf_max, 1);
        act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "x2_inf");

        let old = std::mem::replace(&mut lb[0], f64::NEG_INFINITY);
        assert!(act.apply_bound_delta(vals[0], true, old, lb[0]));
        assert_eq!(act.inf_min, 1);
        act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "x0_back_inf");
    }

    #[test]
    fn catastrophic_cancellation_triggers_refresh_and_stays_outward_sound() {
        let cols = [0usize, 1, 2];
        let vals = [1e15, -1e15, 0.3];
        let mut lb = [0.0, 0.0, 0.0];
        let ub = [1.0, 1.0, 10.0];
        let (mut act, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);
        assert!(!act.needs_refresh);

        let old = std::mem::replace(&mut lb[0], 1.0);
        act.apply_bound_delta(vals[0], true, old, lb[0]);
        assert!(act.needs_refresh, "cancellation must flag needs_refresh");
        act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "post_cancel");

        let (refreshed, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);
        assert!(!refreshed.needs_refresh);
        assert!(refreshed.fin_min <= 0.0 && refreshed.fin_min >= -1e-9);
        refreshed.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "refreshed");
    }

    #[test]
    fn many_irrational_updates_never_overestimate_min_or_underestimate_max() {
        let cols = [0usize, 1, 2, 3, 4];
        let vals = [0.1, -0.3, 0.7, -1.0 / 3.0, 1.0 / 7.0];
        let mut lb = [0.0; 5];
        let mut ub = [100.0; 5];
        let (mut act, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);

        let mut rng = 0x1234_5678_9abc_def0_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..200 {
            let j = (next_u64() as usize) % 5;
            let is_lower = (next_u64() & 1) == 0;
            let frac = ((next_u64() % 1000) as f64) / 1000.0;
            let (old, new) = if is_lower {
                let n = lb[j] + frac * (ub[j] - lb[j]) * 0.1;
                (std::mem::replace(&mut lb[j], n), n)
            } else {
                let n = ub[j] - frac * (ub[j] - lb[j]) * 0.1;
                (std::mem::replace(&mut ub[j], n), n)
            };
            act.apply_bound_delta(vals[j], is_lower, old, new);
            act.assert_sound_against::<false>(&cols, &vals, &lb, &ub, "fuzz_step");
            if step == (INC_ACT_REFRESH_UPDATES as usize) {
                assert!(act.needs_exact_refresh());
                let (refreshed, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);
                act = refreshed;
            }
        }
    }

    #[test]
    fn directed_derivation_never_over_tightens_boundary_solution() {
        let cols = [0usize, 1, 2];
        let vals = [0.3, 0.1, 0.2];
        let lb = [0.0, 1.0, 1.0];
        let ub = [10.0, 1.0, 1.0];
        let (act, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);
        let derived = act.as_row_activity().derive_tightened_directed(
            crate::problem::VarType::Continuous,
            (None, Some(0.6)),
            vals[0],
            (lb[0], ub[0]),
        );
        assert!(derived.is_some(), "should tighten x0 ub");
        if let Some(d) = derived {
            assert!(d.imp_u);
            assert!(
                d.eff_u >= 1.0,
                "directed ub must never cut off x0=1.0, got {}",
                d.eff_u
            );
        }
    }

    #[test]
    fn col_bound_delta_and_slot_match_exact_scan_across_unit_pm1_general_and_infinite() {
        let cols = [0usize, 1, 2, 3, 4];
        let vals = [1.0, -1.0, 0.3, -1.0 / 7.0, 2.5];
        let mut lb = [0.0, 2.0, f64::NEG_INFINITY, -3.0, 0.0];
        let mut ub = [1.0, 5.0, 10.0, f64::INFINITY, 4.0];

        let (init, _) = IncRowAct::scan_outward::<false>(&cols, &vals, &lb, &ub);
        let mut slot = RowActSlot::from_act(init, 1, true);
        slot.to_act()
            .assert_sound_against::<false>(&cols, &vals, &lb, &ub, "slot_init");

        let steps: [(usize, bool, f64); 9] = [
            (0, true, 1.0),            // binary 0 -> 1 (unit_sign = +1, a = +1)
            (1, true, 3.0),            // general int 2 -> 3 (unit_sign = +1, a = -1)
            (1, false, 4.0),           // general int 5 -> 4 (unit_sign = -1, a = -1)
            (2, true, -2.5),           // -inf -> finite (slow path)
            (3, false, 7.25),          // +inf -> finite (slow path)
            (2, false, 6.125),         // finite general coeff a = 0.3
            (3, true, -1.0 / 3.0),     // finite irrational coeff a = -1/7
            (4, true, 1.0),            // unit_sign = +1 with general a = 2.5
            (3, false, f64::INFINITY), // finite -> +inf reversal
        ];
        for (idx, &(j, is_lower, new_b)) in steps.iter().enumerate() {
            let old_b = if is_lower {
                std::mem::replace(&mut lb[j], new_b)
            } else {
                std::mem::replace(&mut ub[j], new_b)
            };
            let cd = ColBoundDelta::new(old_b, new_b);
            let _ = slot.apply_col_delta(vals[j], is_lower, cd);
            slot.to_act().assert_sound_against::<false>(
                &cols,
                &vals,
                &lb,
                &ub,
                &format!("slot_step_{idx}"),
            );
        }
    }

    #[test]
    fn row_act_baseline_sync_bounds_matches_fresh_build_across_tighten_widen_and_threshold() {
        let row_lhs = [f64::NEG_INFINITY, -5.0];
        let row_rhs = [10.0, 12.0];
        let row_starts = [0usize, 3, 6];
        let row_cols = [0usize, 1, 2, 0, 2, 3];
        let row_vals = [1.0, -2.5, 0.3, -1.0, 4.0, 0.7];
        let col_starts = [0usize, 2, 3, 5, 6];
        let col_rows = [0usize, 1, 0, 0, 1, 1];
        let col_vals = [1.0, -1.0, -2.5, 0.3, 4.0, 0.7];

        let mut lb = [0.0, -1.0, 0.0, f64::NEG_INFINITY];
        let mut ub = [5.0, 4.0, 3.0, 10.0];
        let mut base = RowActBaseline::build(
            (&row_lhs, &row_rhs),
            (&row_starts, &row_cols, &row_vals),
            (&lb, &ub),
            |_| true,
        );
        assert_eq!(base.version(), 1);
        assert!(base.matches_bounds(&lb, &ub));
        assert!(!base.sync_bounds(
            (&row_lhs, &row_rhs),
            (&col_starts, &col_rows, &col_vals),
            (&row_starts, &row_cols, &row_vals),
            (&lb, &ub),
            |_| true,
        ));

        // Incremental tightening + finite<-inf transition.
        lb[0] = 2.0;
        lb[3] = -2.0;
        assert!(base.sync_bounds(
            (&row_lhs, &row_rhs),
            (&col_starts, &col_rows, &col_vals),
            (&row_starts, &row_cols, &row_vals),
            (&lb, &ub),
            |_| true,
        ));
        assert_eq!(base.version(), 2);
        assert!(base.matches_bounds(&lb, &ub));
        for r in 0..2 {
            let (s, e) = (row_starts[r], row_starts[r + 1]);
            base.slots[r].to_act().assert_sound_against::<false>(
                &row_cols[s..e],
                &row_vals[s..e],
                &lb,
                &ub,
                "sync_tighten",
            );
        }

        // Widening a bound back to infinity must expand max_span and keep inf_count exact.
        ub[2] = f64::INFINITY;
        assert!(base.sync_bounds(
            (&row_lhs, &row_rhs),
            (&col_starts, &col_rows, &col_vals),
            (&row_starts, &row_cols, &row_vals),
            (&lb, &ub),
            |_| true,
        ));
        assert_eq!(base.version(), 3);
        assert!(!base.meta[0].max_span.is_finite());
        assert!(!base.meta[1].max_span.is_finite());
        for r in 0..2 {
            let (s, e) = (row_starts[r], row_starts[r + 1]);
            base.slots[r].to_act().assert_sound_against::<false>(
                &row_cols[s..e],
                &row_vals[s..e],
                &lb,
                &ub,
                "sync_widen_inf",
            );
        }
    }
}
