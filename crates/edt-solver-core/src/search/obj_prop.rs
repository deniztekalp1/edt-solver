//! Certified outward-rounded objective-based bound propagation (`min_obj_offset + sum c_j x_j <= cutoff_rhs`).
//!
//! All lower-bound activity accumulations round strictly downward and all derived variable
//! bounds round strictly outward (upper bounds up, lower bounds down), guaranteeing that no
//! feasible solution strictly better than the verified incumbent is ever eliminated.

use crate::lp::LpProblem;
use crate::lp::safe_dual::{add_directed, term_bound_down};
use crate::problem::{MipProblem, VarType};
use crate::reformulate::ObjLattice;
use crate::row_activity::MAX_FINITE_BOUND;
use crate::search::BOUND_TOL;

const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
const INCREMENTAL_MIN_TERMS: usize = 256;
const MIN_DERIVE_COEFF: f64 = 1e-9;

/// Certified incumbent objective cutoff in canonical minimization space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ObjCutoff {
    /// Verified incumbent objective in canonical minimization space (used for dual clamping).
    pub(super) inc_min_obj: f64,
    /// Certified upper bound on `min_obj_offset + sum c_j x_j` satisfied by every strictly
    /// better feasible solution.
    pub(super) cutoff_rhs: f64,
}

impl ObjCutoff {
    /// Constructs a certified cutoff from a verified incumbent objective in canonical minimization space.
    #[must_use]
    pub(super) fn from_incumbent(
        inc_min_obj: f64,
        lattice: Option<ObjLattice>,
        obj_is_integral: bool,
    ) -> Option<Self> {
        if !inc_min_obj.is_finite() {
            return None;
        }
        let step = lattice
            .map(|l| l.step)
            .filter(|&s| s.is_finite() && s > 0.0)
            .or_else(|| obj_is_integral.then_some(1.0));
        if let Some(s) = step {
            let margin = (1e-4 * s).max(1e-7 * (1.0 + inc_min_obj.abs()));
            let raw = (inc_min_obj - s) + margin;
            if margin < 0.1 * s
                && raw.is_finite()
                && raw > inc_min_obj - s
                && raw < inc_min_obj - 0.5 * s
            {
                return Some(Self {
                    inc_min_obj,
                    cutoff_rhs: raw,
                });
            }
        }
        let fallback_rhs = inc_min_obj + 1e-6 * (1.0 + inc_min_obj.abs());
        fallback_rhs.is_finite().then_some(Self {
            inc_min_obj,
            cutoff_rhs: fallback_rhs,
        })
    }
}

/// Exact outward-rounded product `a * b` (`up = true` rounds toward `+inf`, `up = false` toward `-inf`).
#[inline]
pub(super) fn mul_directed(a: f64, b: f64, up: bool) -> Option<f64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some(0.0);
    }
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let e = a.mul_add(b, -p);
    let out = if p.abs() >= NORM_THRESHOLD && e.is_finite() {
        if up {
            if e > 0.0 { p.next_up() } else { p }
        } else if e < 0.0 {
            p.next_down()
        } else {
            p
        }
    } else if up {
        p.next_up()
    } else {
        p.next_down()
    };
    out.is_finite().then_some(out)
}

/// Certified upper bound on `coeff * b` (`>= coeff * b`).
#[inline]
pub(super) fn term_bound_up(coeff: f64, b: f64) -> Option<f64> {
    mul_directed(coeff, b, true)
}

/// Exact outward-rounded quotient `num / den` (`up = true` rounds toward `+inf`, `up = false` toward `-inf`).
#[inline]
pub(super) fn div_directed(num: f64, den: f64, up: bool) -> Option<f64> {
    if !num.is_finite() || !den.is_finite() || den == 0.0 {
        return None;
    }
    if num == 0.0 {
        return Some(0.0);
    }
    let q = num / den;
    if !q.is_finite() {
        return None;
    }
    let r = (-q).mul_add(den, num);
    let need_step = if !r.is_finite() || (r == 0.0 && num.abs() < 2.0 * NORM_THRESHOLD) {
        true
    } else if den > 0.0 {
        if up { r > 0.0 } else { r < 0.0 }
    } else if up {
        r < 0.0
    } else {
        r > 0.0
    };
    let out = if need_step {
        if up { q.next_up() } else { q.next_down() }
    } else {
        q
    };
    out.is_finite().then_some(out)
}

#[inline]
fn compute_span_up(coeff: f64, lb: f64, ub: f64) -> f64 {
    if !lb.is_finite() || !ub.is_finite() {
        return f64::INFINITY;
    }
    if ub <= lb {
        return 0.0;
    }
    let diff_up = add_directed(ub, -lb, true);
    mul_directed(coeff.abs(), diff_up, true).unwrap_or(f64::INFINITY)
}

/// Single nonzero canonical minimization objective term.
#[derive(Debug, Clone, Copy)]
pub(super) struct ObjTerm {
    pub(super) col: u32,
    pub(super) coeff: f64,
    pub(super) root_max_span: f64,
}

/// Cached objective term table and certified root lower-bound baseline for fast propagation.
#[derive(Debug, Clone)]
pub(super) struct ObjPropModel {
    min_obj_offset: f64,
    terms: Vec<ObjTerm>,
    col_to_term: Vec<u32>,
    root_fin_min_lo: f64,
    root_inf_min: u32,
    root_unique_inf_term: Option<usize>,
    root_min_bnd: Vec<f64>,
    root_term_hi: Vec<f64>,
}

/// Options controlling a single objective propagation sweep.
#[derive(Debug, Clone, Copy)]
pub(super) struct ObjSweepOpts<'a> {
    /// Deduplicated term indices whose bounds may differ from the cached root baseline.
    /// Must only be `Some` when the caller certifies `[lb, ub]` is a tightening of the root baseline.
    pub(super) touched_from_root: Option<&'a [usize]>,
    /// True iff `[lb, ub]` is a sub-box of the cached root baseline, enabling `root_max_span` early exit.
    pub(super) can_use_root_span_break: bool,
    /// Hard upper bound on objective terms evaluated + scanned during this sweep.
    pub(super) max_terms: usize,
}

/// Result status of a single objective propagation sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjSweepResult {
    CutoffPruned,
    Tightened(u64),
    NoTightening,
}

/// Sweep result paired with the exact number of objective terms processed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ObjSweepOutcome {
    pub(super) result: ObjSweepResult,
    pub(super) terms_used: usize,
}

#[derive(Debug, Clone, Copy)]
struct MinActivity {
    fin_min_lo: f64,
    inf_min: u32,
    unique_inf: Option<usize>,
    terms_used: usize,
}

impl ObjPropModel {
    /// Builds an objective propagation model from `lp` and initial root bounds `(root_lb, root_ub)`.
    /// Retains ALL columns with `lp.obj[j] != 0.0` so tiny coefficients on unbounded variables
    /// can never be silently dropped from `inf_min`.
    #[must_use]
    pub(super) fn build(lp: &LpProblem, root_lb: &[f64], root_ub: &[f64]) -> Self {
        let n = lp.num_cols.min(lp.obj.len());
        let mut min_obj_offset = lp.min_obj_offset;
        let mut terms = Vec::new();
        for (j, &c) in lp.obj.iter().take(n).enumerate() {
            if !c.is_finite() {
                min_obj_offset = f64::NAN;
                continue;
            }
            if c == 0.0 {
                continue;
            }
            terms.push(ObjTerm {
                col: j as u32,
                coeff: c,
                root_max_span: 0.0,
            });
        }
        let mut model = Self {
            min_obj_offset,
            terms,
            col_to_term: vec![u32::MAX; n],
            root_fin_min_lo: f64::NAN,
            root_inf_min: 0,
            root_unique_inf_term: None,
            root_min_bnd: Vec::new(),
            root_term_hi: Vec::new(),
        };
        model.refresh_root_baseline(root_lb, root_ub);
        model
    }

    /// Recomputes `root_max_span`, re-sorts terms deterministically, and rebuilds `col_to_term`
    /// plus the certified root lower-bound baseline.
    pub(super) fn refresh_root_baseline(&mut self, root_lb: &[f64], root_ub: &[f64]) {
        for term in &mut self.terms {
            let j = term.col as usize;
            term.root_max_span = compute_span_up(term.coeff, root_lb[j], root_ub[j]);
        }
        self.terms.sort_by(|a, b| {
            b.root_max_span
                .total_cmp(&a.root_max_span)
                .then_with(|| a.col.cmp(&b.col))
        });
        self.col_to_term.fill(u32::MAX);
        let k_len = self.terms.len();
        self.root_min_bnd.resize(k_len, 0.0);
        self.root_term_hi.resize(k_len, f64::NAN);

        let mut fin_lo = self.min_obj_offset;
        let mut inf_cnt = 0u32;
        let mut uniq_inf = None;

        for (idx, term) in self.terms.iter().enumerate() {
            let j = term.col as usize;
            self.col_to_term[j] = idx as u32;
            let b = if term.coeff > 0.0 {
                root_lb[j]
            } else {
                root_ub[j]
            };
            self.root_min_bnd[idx] = b;
            if let (Some(lo), Some(hi)) = (
                term_bound_down(term.coeff, root_lb[j], root_ub[j]),
                term_bound_up(term.coeff, b),
            ) {
                fin_lo = add_directed(fin_lo, lo, false);
                self.root_term_hi[idx] = hi;
            } else {
                inf_cnt = inf_cnt.saturating_add(1);
                uniq_inf = if inf_cnt == 1 { Some(idx) } else { None };
                self.root_term_hi[idx] = f64::NAN;
            }
        }
        self.root_fin_min_lo = fin_lo;
        self.root_inf_min = inf_cnt;
        self.root_unique_inf_term = uniq_inf;
    }

    #[inline]
    #[must_use]
    pub(super) fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    #[inline]
    #[must_use]
    pub(super) fn num_terms(&self) -> usize {
        self.terms.len()
    }

    #[inline]
    #[must_use]
    pub(super) fn term_index(&self, col: usize) -> Option<usize> {
        self.col_to_term
            .get(col)
            .copied()
            .filter(|&idx| idx != u32::MAX)
            .map(|idx| idx as usize)
    }

    /// Returns `true` iff tightening `col` in direction `is_lower` moves its minimizing endpoint
    /// and can increase the objective's minimum activity.
    #[inline]
    #[must_use]
    pub(super) fn bound_change_tightens_min(&self, term_idx: usize, is_lower: bool) -> bool {
        let c = self.terms[term_idx].coeff;
        (is_lower && c > 0.0) || (!is_lower && c < 0.0)
    }

    fn eval_min_activity_direct(&self, lb: &[f64], ub: &[f64]) -> Option<MinActivity> {
        if !self.min_obj_offset.is_finite() {
            return None;
        }
        let mut fin_lo = self.min_obj_offset;
        let mut inf_cnt = 0u32;
        let mut uniq_inf = None;
        for (idx, term) in self.terms.iter().enumerate() {
            let j = term.col as usize;
            if let Some(lo) = term_bound_down(term.coeff, lb[j], ub[j]) {
                fin_lo = add_directed(fin_lo, lo, false);
                if !fin_lo.is_finite() {
                    return None;
                }
            } else {
                inf_cnt = inf_cnt.saturating_add(1);
                uniq_inf = if inf_cnt == 1 { Some(idx) } else { None };
                if inf_cnt >= 2 {
                    return Some(MinActivity {
                        fin_min_lo: fin_lo,
                        inf_min: inf_cnt,
                        unique_inf: None,
                        terms_used: idx + 1,
                    });
                }
            }
        }
        Some(MinActivity {
            fin_min_lo: fin_lo,
            inf_min: inf_cnt,
            unique_inf: uniq_inf,
            terms_used: self.terms.len(),
        })
    }

    fn eval_min_activity_incremental(
        &self,
        lb: &[f64],
        ub: &[f64],
        touched: &[usize],
    ) -> Option<MinActivity> {
        if !self.root_fin_min_lo.is_finite() || self.root_inf_min > 1 {
            return None;
        }
        let mut fin_lo = self.root_fin_min_lo;
        let mut inf_cnt = self.root_inf_min;
        let mut uniq_inf = self.root_unique_inf_term;

        for &t_idx in touched {
            let term = self.terms[t_idx];
            let j = term.col as usize;
            let new_bnd = if term.coeff > 0.0 { lb[j] } else { ub[j] };
            let old_bnd = self.root_min_bnd[t_idx];
            if new_bnd == old_bnd {
                continue;
            }
            let old_hi = self.root_term_hi[t_idx];
            if old_hi.is_finite() {
                let new_lo = term_bound_down(term.coeff, lb[j], ub[j])?;
                let delta_lo = add_directed(new_lo, -old_hi, false);
                fin_lo = add_directed(fin_lo, delta_lo, false);
                if !fin_lo.is_finite() {
                    return None;
                }
            } else {
                if !new_bnd.is_finite() {
                    continue;
                }
                let new_lo = term_bound_down(term.coeff, lb[j], ub[j])?;
                fin_lo = add_directed(fin_lo, new_lo, false);
                if !fin_lo.is_finite() {
                    return None;
                }
                inf_cnt = inf_cnt.saturating_sub(1);
                if uniq_inf == Some(t_idx) {
                    uniq_inf = None;
                }
            }
        }
        Some(MinActivity {
            fin_min_lo: fin_lo,
            inf_min: inf_cnt,
            unique_inf: uniq_inf,
            terms_used: touched.len(),
        })
    }

    /// Runs one certified objective propagation sweep over `[lb, ub]` against `cutoff`.
    /// Calls `on_tighten(col, is_lower, new_bound, prev_bound)` for every tightened bound.
    pub(super) fn sweep(
        &self,
        reduced: &MipProblem,
        cutoff: ObjCutoff,
        bounds: (&mut [f64], &mut [f64]),
        opts: ObjSweepOpts<'_>,
        mut on_tighten: impl FnMut(usize, bool, f64, f64),
    ) -> ObjSweepOutcome {
        if self.terms.is_empty() || !self.min_obj_offset.is_finite() || opts.max_terms == 0 {
            return ObjSweepOutcome {
                result: ObjSweepResult::NoTightening,
                terms_used: 0,
            };
        }
        let (lb, ub) = bounds;
        let can_incremental = opts.touched_from_root.is_some_and(|touched| {
            self.terms.len() > INCREMENTAL_MIN_TERMS
                && self.root_inf_min <= 1
                && touched.len() < self.terms.len() / 4
                && self.root_fin_min_lo.is_finite()
                && touched.len() <= opts.max_terms
        });

        let act = if can_incremental
            && let Some(touched) = opts.touched_from_root
            && let Some(inc_act) = self.eval_min_activity_incremental(lb, ub, touched)
        {
            inc_act
        } else {
            if self.terms.len() > opts.max_terms {
                return ObjSweepOutcome {
                    result: ObjSweepResult::NoTightening,
                    terms_used: 0,
                };
            }
            let Some(direct_act) = self.eval_min_activity_direct(lb, ub) else {
                return ObjSweepOutcome {
                    result: ObjSweepResult::NoTightening,
                    terms_used: self.terms.len(),
                };
            };
            direct_act
        };

        let mut terms_used = act.terms_used;
        if act.inf_min >= 2 {
            crate::work::add(terms_used.max(1) as u64);
            return ObjSweepOutcome {
                result: ObjSweepResult::NoTightening,
                terms_used,
            };
        }
        if act.inf_min == 0 && act.fin_min_lo > cutoff.cutoff_rhs {
            crate::work::add(terms_used.max(1) as u64);
            return ObjSweepOutcome {
                result: ObjSweepResult::CutoffPruned,
                terms_used,
            };
        }

        let slack_hi = add_directed(cutoff.cutoff_rhs, -act.fin_min_lo, true);
        if !slack_hi.is_finite() {
            crate::work::add(terms_used.max(1) as u64);
            return ObjSweepOutcome {
                result: ObjSweepResult::NoTightening,
                terms_used,
            };
        }

        if act.inf_min == 1 {
            let result = self.derive_unique_inf(
                reduced,
                act.unique_inf,
                slack_hi,
                (lb, ub),
                &mut on_tighten,
            );
            terms_used = terms_used.saturating_add(1);
            crate::work::add(terms_used.max(1) as u64);
            return ObjSweepOutcome { result, terms_used };
        }

        let slack_lo_break = add_directed(cutoff.cutoff_rhs, -act.fin_min_lo, false);
        let scan_budget = opts.max_terms.saturating_sub(terms_used);
        let (result, scanned) = self.derive_finite_terms(
            reduced,
            (slack_hi, slack_lo_break),
            (opts.can_use_root_span_break, scan_budget),
            (lb, ub),
            &mut on_tighten,
        );
        terms_used = terms_used.saturating_add(scanned);
        crate::work::add(terms_used.max(1) as u64);
        ObjSweepOutcome { result, terms_used }
    }

    fn derive_unique_inf(
        &self,
        reduced: &MipProblem,
        unique_inf: Option<usize>,
        slack_hi: f64,
        bounds: (&mut [f64], &mut [f64]),
        on_tighten: &mut impl FnMut(usize, bool, f64, f64),
    ) -> ObjSweepResult {
        let Some(u_idx) = unique_inf else {
            return ObjSweepResult::NoTightening;
        };
        let term = self.terms[u_idx];
        let c = term.coeff;
        if c.abs() <= MIN_DERIVE_COEFF {
            return ObjSweepResult::NoTightening;
        }
        let j = term.col as usize;
        let (lb, ub) = bounds;
        if ub[j] - lb[j] <= BOUND_TOL {
            return ObjSweepResult::NoTightening;
        }
        let (is_lower, raw) = if c > 0.0 {
            let Some(nu) = div_directed(slack_hi, c, true) else {
                return ObjSweepResult::NoTightening;
            };
            (false, nu)
        } else {
            let Some(nl) = div_directed(slack_hi, c, false) else {
                return ObjSweepResult::NoTightening;
            };
            (true, nl)
        };
        match apply_derived_bound(reduced, j, is_lower, raw, (lb, ub), on_tighten) {
            BoundUpdate::Pruned => ObjSweepResult::CutoffPruned,
            BoundUpdate::Tightened => ObjSweepResult::Tightened(1),
            BoundUpdate::Unchanged => ObjSweepResult::NoTightening,
        }
    }

    fn derive_finite_terms(
        &self,
        reduced: &MipProblem,
        slacks: (f64, f64),
        scan_opts: (bool, usize),
        bounds: (&mut [f64], &mut [f64]),
        on_tighten: &mut impl FnMut(usize, bool, f64, f64),
    ) -> (ObjSweepResult, usize) {
        let (slack_hi, slack_lo_break) = slacks;
        let (can_use_span_break, scan_budget) = scan_opts;
        let (lb, ub) = bounds;
        let mut tightenings = 0u64;
        let mut scanned = 0usize;

        for term in &self.terms {
            if scanned >= scan_budget {
                break;
            }
            if can_use_span_break && slack_lo_break > 0.0 && term.root_max_span < slack_lo_break {
                break;
            }
            scanned += 1;
            let j = term.col as usize;
            if ub[j] - lb[j] <= BOUND_TOL {
                continue;
            }
            let c = term.coeff;
            if c.abs() <= MIN_DERIVE_COEFF {
                continue;
            }
            let (is_lower, raw) = if c > 0.0 {
                let Some(step_hi) = div_directed(slack_hi, c, true) else {
                    continue;
                };
                (false, add_directed(lb[j], step_hi, true))
            } else {
                let Some(step_hi) = div_directed(slack_hi, -c, true) else {
                    continue;
                };
                (true, add_directed(ub[j], -step_hi, false))
            };
            match apply_derived_bound(reduced, j, is_lower, raw, (lb, ub), on_tighten) {
                BoundUpdate::Pruned => return (ObjSweepResult::CutoffPruned, scanned),
                BoundUpdate::Tightened => tightenings += 1,
                BoundUpdate::Unchanged => {}
            }
        }
        let res = if tightenings > 0 {
            ObjSweepResult::Tightened(tightenings)
        } else {
            ObjSweepResult::NoTightening
        };
        (res, scanned)
    }
}

enum BoundUpdate {
    Pruned,
    Tightened,
    Unchanged,
}

fn apply_derived_bound(
    reduced: &MipProblem,
    j: usize,
    is_lower: bool,
    mut b: f64,
    bounds: (&mut [f64], &mut [f64]),
    on_tighten: &mut impl FnMut(usize, bool, f64, f64),
) -> BoundUpdate {
    if !b.is_finite() || b.abs() > MAX_FINITE_BOUND {
        return BoundUpdate::Unchanged;
    }
    let (lb, ub) = bounds;
    let is_int = matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer);
    if is_lower {
        if is_int && (!lb[j].is_finite() || b > lb[j] + BOUND_TOL) {
            b = (b - 1e-7).ceil();
        }
        if b > ub[j] + BOUND_TOL {
            return BoundUpdate::Pruned;
        }
        if !lb[j].is_finite() || b > lb[j] + 1e-7 * (1.0 + lb[j].abs()) {
            let prev = lb[j];
            lb[j] = b;
            on_tighten(j, true, b, prev);
            return BoundUpdate::Tightened;
        }
    } else {
        if is_int && (!ub[j].is_finite() || b < ub[j] - BOUND_TOL) {
            b = (b + 1e-7).floor();
        }
        if lb[j] > b + BOUND_TOL {
            return BoundUpdate::Pruned;
        }
        if !ub[j].is_finite() || b < ub[j] - 1e-7 * (1.0 + ub[j].abs()) {
            let prev = ub[j];
            ub[j] = b;
            on_tighten(j, false, b, prev);
            return BoundUpdate::Tightened;
        }
    }
    BoundUpdate::Unchanged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::reformulate::detect_exact_obj_lattice;
    use crate::search::types::{is_objective_integral, to_min_obj};

    fn mk_var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type,
            lb,
            ub,
            obj,
        }
    }

    fn mk_mip(
        sense: ObjSense,
        offset: f64,
        vars: Vec<Variable>,
        rows: Vec<ConstraintRow>,
    ) -> (MipProblem, LpProblem) {
        let mip = MipProblem::new(
            "obj_prop_test".into(),
            "obj".into(),
            sense,
            offset,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        (mip, lp)
    }

    #[test]
    fn directed_mul_and_div_enclose_exact_values_including_negatives_and_subnormals() {
        // 1/3 and -1/3
        let q_hi = div_directed(1.0, 3.0, true).unwrap_or(f64::NAN);
        let q_lo = div_directed(1.0, 3.0, false).unwrap_or(f64::NAN);
        assert!(q_lo < q_hi);
        assert!(q_lo * 3.0 <= 1.0 && q_hi * 3.0 >= 1.0);

        let nq_hi = div_directed(1.0, -3.0, true).unwrap_or(f64::NAN);
        let nq_lo = div_directed(1.0, -3.0, false).unwrap_or(f64::NAN);
        assert!(nq_lo < nq_hi);
        assert!((-nq_lo).mul_add(-3.0, 1.0) <= 0.0);
        assert!((-nq_hi).mul_add(-3.0, 1.0) >= 0.0);

        // Exact division stays exact (no unnecessary ULP drift).
        assert_eq!(div_directed(10.0, 4.0, true), Some(2.5));
        assert_eq!(div_directed(10.0, 4.0, false), Some(2.5));
        assert_eq!(div_directed(-10.0, -4.0, true), Some(2.5));
        assert_eq!(div_directed(-10.0, -4.0, false), Some(2.5));

        // Exact multiplication stays exact; inexact encloses.
        assert_eq!(mul_directed(3.0, 7.0, true), Some(21.0));
        assert_eq!(mul_directed(3.0, 7.0, false), Some(21.0));
        let a = 1.0_f64 + 1e-12;
        let b = 1.0_f64 + 3e-12;
        let m_lo = mul_directed(a, b, false).unwrap_or(f64::NAN);
        let m_hi = mul_directed(a, b, true).unwrap_or(f64::NAN);
        assert!(m_lo <= m_hi);
        assert!(a.mul_add(b, -m_lo) >= 0.0);
        assert!(a.mul_add(b, -m_hi) <= 0.0);

        // Subnormal underflow encloses strictly away from zero.
        let sub_lo = mul_directed(1e-200, 1e-200, false).unwrap_or(f64::NAN);
        let sub_hi = mul_directed(1e-200, 1e-200, true).unwrap_or(f64::NAN);
        assert!(sub_lo <= 0.0 && sub_hi > 0.0);

        // Non-finite / zero denominator rejected.
        assert_eq!(div_directed(1.0, 0.0, true), None);
        assert_eq!(mul_directed(f64::INFINITY, 2.0, true), None);
    }

    #[test]
    fn cutoff_handles_lattice_steps_huge_incumbent_and_continuous_objectives() {
        assert!(ObjCutoff::from_incumbent(f64::NAN, None, true).is_none());
        assert!(ObjCutoff::from_incumbent(f64::INFINITY, None, true).is_none());

        // Step 5 lattice: z* = 20 -> strictly better <= 15, cutoff_rhs in (15, 17.5).
        let c5 = ObjCutoff::from_incumbent(
            20.0,
            Some(ObjLattice {
                step: 5.0,
                offset: 0.0,
            }),
            true,
        )
        .unwrap_or(ObjCutoff {
            inc_min_obj: 0.0,
            cutoff_rhs: 0.0,
        });
        assert!(c5.cutoff_rhs > 15.0 && c5.cutoff_rhs < 17.5);

        // Step 0.5 dyadic lattice: z* = 1.25 -> strictly better <= 0.75, cutoff_rhs in (0.75, 1.0).
        let c_half = ObjCutoff::from_incumbent(
            1.25,
            Some(ObjLattice {
                step: 0.5,
                offset: 0.25,
            }),
            false,
        )
        .unwrap_or(ObjCutoff {
            inc_min_obj: 0.0,
            cutoff_rhs: 0.0,
        });
        assert!(c_half.cutoff_rhs > 0.75 && c_half.cutoff_rhs < 1.0);

        // Integer objective without lattice: step = 1.0.
        let c1 = ObjCutoff::from_incumbent(10.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: 0.0,
            cutoff_rhs: 0.0,
        });
        assert!(c1.cutoff_rhs > 9.0 && c1.cutoff_rhs < 9.5);

        // Huge |z*| = 1e15 with step 1.0 falls back to non-lattice cutoff (> z*).
        let c_huge = ObjCutoff::from_incumbent(1e15, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: 0.0,
            cutoff_rhs: 0.0,
        });
        assert!(c_huge.cutoff_rhs > 1e15);

        // Continuous objective: cutoff_rhs > z*.
        let c_cont = ObjCutoff::from_incumbent(10.0, None, false).unwrap_or(ObjCutoff {
            inc_min_obj: 0.0,
            cutoff_rhs: 0.0,
        });
        assert!(c_cont.cutoff_rhs > 10.0);
    }

    #[test]
    fn huge_cancelling_terms_never_false_prune_or_unsoundly_tighten() {
        let (mip, lp) = mk_mip(
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("big_pos", VarType::Continuous, 1e15, 1e15, 1.0),
                mk_var("big_neg", VarType::Continuous, 1e15, 1e15, -1.0),
                mk_var("x", VarType::Integer, 0.0, 10.0, 1.0),
            ],
            Vec::new(),
        );
        let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);
        // True objective is x in [0, 10]. With inc = 1.0 (continuous), cutoff_rhs > 1.0,
        // x = 0 and x = 1 are feasible; must NOT prune and must NOT tighten x below 1.
        let cutoff = ObjCutoff::from_incumbent(1.0, None, false).unwrap_or(ObjCutoff {
            inc_min_obj: 1.0,
            cutoff_rhs: 1.0,
        });
        let mut lb = lp.col_lb.clone();
        let mut ub = lp.col_ub.clone();
        let out = model.sweep(
            &mip,
            cutoff,
            (&mut lb, &mut ub),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_ne!(out.result, ObjSweepResult::CutoffPruned);
        assert!(lb[2] <= 0.0 && ub[2] >= 1.0);
    }

    #[test]
    fn tiny_nonzero_coeff_with_unbounded_var_is_never_dropped_from_inf_min() {
        // x0 has tiny coeff 1e-12 and lb = -inf; x1 has coeff 10 and lb = 0, ub = 10.
        // Because x0 can make objective arbitrarily small, we must NOT prune or tighten x1!
        let (mip, lp) = mk_mip(
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Continuous, f64::NEG_INFINITY, 0.0, 1e-12),
                mk_var("x1", VarType::Integer, 0.0, 10.0, 10.0),
            ],
            Vec::new(),
        );
        let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);
        assert_eq!(model.num_terms(), 2);
        let cutoff = ObjCutoff::from_incumbent(-100.0, None, false).unwrap_or(ObjCutoff {
            inc_min_obj: -100.0,
            cutoff_rhs: -100.0,
        });
        let mut lb = lp.col_lb.clone();
        let mut ub = lp.col_ub.clone();
        let out = model.sweep(
            &mip,
            cutoff,
            (&mut lb, &mut ub),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_eq!(out.result, ObjSweepResult::NoTightening);
        assert_eq!(ub[1], 10.0);
    }

    #[test]
    fn unique_infinite_term_derives_finite_bound_and_two_infs_do_nothing() {
        // inf_min == 1: -2 * x0 + 5 * x1 <= 4.0001 with x0 in [0, +inf), x1 in [2, 10].
        // fin_min_lo = 10.0 -> -2 * x0 <= 4.0001 - 10 = -5.9999 -> x0 >= 2.99995 -> ceil => x0 >= 3.
        let (mip, lp) = mk_mip(
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Integer, 0.0, f64::INFINITY, -2.0),
                mk_var("x1", VarType::Integer, 2.0, 10.0, 5.0),
            ],
            Vec::new(),
        );
        let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);
        let cutoff = ObjCutoff::from_incumbent(5.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: 5.0,
            cutoff_rhs: 4.0001,
        });
        let mut lb = lp.col_lb.clone();
        let mut ub = lp.col_ub.clone();
        let out = model.sweep(
            &mip,
            cutoff,
            (&mut lb, &mut ub),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_eq!(out.result, ObjSweepResult::Tightened(1));
        assert!((lb[0] - 3.0).abs() < 1e-9, "got lb[0]={}", lb[0]);
        assert_eq!(ub[1], 10.0);

        // Once x0 gets an upper bound (e.g. from a constraint: x0 <= 4), inf_min drops to 0,
        // fin_min = -8 + 10 = 2, slack = 2.0001 -> x1 <= 2 + 2.0001 / 5 = 2.4 -> x1 <= 2!
        ub[0] = 4.0;
        let out2 = model.sweep(
            &mip,
            cutoff,
            (&mut lb, &mut ub),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_eq!(out2.result, ObjSweepResult::Tightened(1));
        assert!((ub[1] - 2.0).abs() < 1e-9, "got ub[1]={}", ub[1]);

        // inf_min >= 2 conservatively does nothing.
        let (mip2, lp2) = mk_mip(
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Integer, 0.0, f64::INFINITY, -2.0),
                mk_var("x1", VarType::Integer, f64::NEG_INFINITY, 10.0, 5.0),
            ],
            Vec::new(),
        );
        let model2 = ObjPropModel::build(&lp2, &lp2.col_lb, &lp2.col_ub);
        let mut lb2 = lp2.col_lb.clone();
        let mut ub2 = lp2.col_ub.clone();
        let out_inf2 = model2.sweep(
            &mip2,
            cutoff,
            (&mut lb2, &mut ub2),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_eq!(out_inf2.result, ObjSweepResult::NoTightening);
    }

    #[test]
    fn incremental_baseline_matches_direct_scan_above_256_terms_for_inf0_and_inf1() {
        let n = 300usize;
        // Case A: all finite (inf_min == 0).
        let vars: Vec<Variable> = (0..n)
            .map(|j| {
                let c = if j % 3 == 0 {
                    -((j % 7 + 1) as f64)
                } else {
                    (j % 11 + 1) as f64
                };
                mk_var(&format!("x{j}"), VarType::Integer, 0.0, 5.0, c)
            })
            .collect();
        let (mip, lp) = mk_mip(ObjSense::Minimize, 3.0, vars, Vec::new());
        let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);

        let mut lb_inc = lp.col_lb.clone();
        let mut ub_inc = lp.col_ub.clone();
        let mut touched_cols = vec![0usize, 1, 5, 17, 42, 128, 299];
        for &c in &touched_cols {
            if lp.obj[c] > 0.0 {
                lb_inc[c] = 3.0;
            } else {
                ub_inc[c] = 2.0;
            }
        }
        let mut lb_dir = lb_inc.clone();
        let mut ub_dir = ub_inc.clone();
        let touched_terms: Vec<usize> = touched_cols
            .drain(..)
            .filter_map(|c| model.term_index(c))
            .collect();

        // Pick cutoff slightly above current min activity so several terms tighten.
        let act_dir = model
            .eval_min_activity_direct(&lb_dir, &ub_dir)
            .unwrap_or(MinActivity {
                fin_min_lo: 0.0,
                inf_min: 0,
                unique_inf: None,
                terms_used: 0,
            });
        let cutoff = ObjCutoff {
            inc_min_obj: act_dir.fin_min_lo + 12.0,
            cutoff_rhs: act_dir.fin_min_lo + 11.0001,
        };

        let out_inc = model.sweep(
            &mip,
            cutoff,
            (&mut lb_inc, &mut ub_inc),
            ObjSweepOpts {
                touched_from_root: Some(&touched_terms),
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        let out_dir = model.sweep(
            &mip,
            cutoff,
            (&mut lb_dir, &mut ub_dir),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: false,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_eq!(out_inc.result, out_dir.result);
        assert_eq!(lb_inc, lb_dir);
        assert_eq!(ub_inc, ub_dir);

        // Case B: root has inf_min == 1, node tightens that column to finite (inf_min 1 -> 0).
        let mut vars_inf = mip.vars.clone();
        vars_inf[10].lb = f64::NEG_INFINITY;
        vars_inf[10].obj = 4.0;
        let (mip_inf, lp_inf) = mk_mip(ObjSense::Minimize, 0.0, vars_inf, Vec::new());
        let model_inf = ObjPropModel::build(&lp_inf, &lp_inf.col_lb, &lp_inf.col_ub);
        let mut lb_i = lp_inf.col_lb.clone();
        let mut ub_i = lp_inf.col_ub.clone();
        lb_i[10] = 1.0;
        let mut lb_d = lb_i.clone();
        let mut ub_d = ub_i.clone();
        let act_d = model_inf
            .eval_min_activity_direct(&lb_d, &ub_d)
            .unwrap_or(MinActivity {
                fin_min_lo: 0.0,
                inf_min: 0,
                unique_inf: None,
                terms_used: 0,
            });
        let cutoff_inf = ObjCutoff {
            inc_min_obj: act_d.fin_min_lo + 6.0,
            cutoff_rhs: act_d.fin_min_lo + 5.0001,
        };
        let t_terms = vec![model_inf.term_index(10).unwrap_or(0)];
        let oi = model_inf.sweep(
            &mip_inf,
            cutoff_inf,
            (&mut lb_i, &mut ub_i),
            ObjSweepOpts {
                touched_from_root: Some(&t_terms),
                can_use_root_span_break: true,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        let od = model_inf.sweep(
            &mip_inf,
            cutoff_inf,
            (&mut lb_d, &mut ub_d),
            ObjSweepOpts {
                touched_from_root: None,
                can_use_root_span_break: false,
                max_terms: usize::MAX,
            },
            |_, _, _, _| {},
        );
        assert_eq!(oi.result, od.result);
        assert_eq!(lb_i, lb_d);
        assert_eq!(ub_i, ub_d);
    }

    #[test]
    fn root_max_span_early_exit_matches_full_scan_exactly() {
        let vars = vec![
            mk_var("small0", VarType::Binary, 0.0, 1.0, 1.0),
            mk_var("big0", VarType::Integer, 0.0, 10.0, 10.0),
            mk_var("med0", VarType::Integer, 0.0, 4.0, -5.0),
            mk_var("small1", VarType::Binary, 0.0, 1.0, -2.0),
            mk_var("big1", VarType::Integer, 0.0, 8.0, -8.0),
            mk_var("tiny", VarType::Binary, 0.0, 1.0, 0.5),
        ];
        let (mip, lp) = mk_mip(ObjSense::Minimize, 0.0, vars, Vec::new());
        let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);

        for slack_add in [0.25, 1.5, 4.0, 15.0, 50.0] {
            let mut lb_fast = lp.col_lb.clone();
            let mut ub_fast = lp.col_ub.clone();
            let mut lb_full = lp.col_lb.clone();
            let mut ub_full = lp.col_ub.clone();
            let min_val = -20.0 - 2.0 - 64.0;
            let cutoff = ObjCutoff {
                inc_min_obj: min_val + slack_add + 1.0,
                cutoff_rhs: min_val + slack_add,
            };
            let o_fast = model.sweep(
                &mip,
                cutoff,
                (&mut lb_fast, &mut ub_fast),
                ObjSweepOpts {
                    touched_from_root: None,
                    can_use_root_span_break: true,
                    max_terms: usize::MAX,
                },
                |_, _, _, _| {},
            );
            let o_full = model.sweep(
                &mip,
                cutoff,
                (&mut lb_full, &mut ub_full),
                ObjSweepOpts {
                    touched_from_root: None,
                    can_use_root_span_break: false,
                    max_terms: usize::MAX,
                },
                |_, _, _, _| {},
            );
            assert_eq!(o_fast.result, o_full.result);
            assert_eq!(lb_fast, lb_full);
            assert_eq!(ub_fast, ub_full);
            assert!(o_fast.terms_used <= o_full.terms_used);
        }
    }

    #[test]
    fn exhaustive_small_domain_soundness_min_max_offset_mixed_vars() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            for offset in [0.0, 2.5, -3.0] {
                for has_cont in [false, true] {
                    let vars = vec![
                        mk_var("b0", VarType::Binary, 0.0, 1.0, 3.0),
                        mk_var("b1", VarType::Binary, 0.0, 1.0, -5.0),
                        mk_var("g0", VarType::Integer, -1.0, 2.0, 4.0),
                        mk_var(
                            "c0",
                            if has_cont {
                                VarType::Continuous
                            } else {
                                VarType::Integer
                            },
                            0.0,
                            2.0,
                            if has_cont { -1.5 } else { -2.0 },
                        ),
                    ];
                    let rows = vec![ConstraintRow {
                        name: "r0".into(),
                        sense: RowSense::Le,
                        lhs: f64::NEG_INFINITY,
                        rhs: 2.0,
                        cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                        vals: vec![1.0, 1.0, 1.0],
                    }];
                    let (mip, lp) = mk_mip(sense, offset, vars, rows);
                    let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);
                    let lattice = detect_exact_obj_lattice(&mip);
                    let is_int = is_objective_integral(&mip);

                    // Enumerate feasible sample points (all integer combos + half steps for c0).
                    let mut pts = Vec::new();
                    for x0 in 0..=1 {
                        for x1 in 0..=1 {
                            for x2 in -1..=2 {
                                if f64::from(x0 + x1 + x2) > 2.0 + 1e-9 {
                                    continue;
                                }
                                let steps = if has_cont { 4 } else { 2 };
                                for s3 in 0..=steps {
                                    let x3 = if has_cont {
                                        f64::from(s3) * 0.5
                                    } else {
                                        f64::from(s3)
                                    };
                                    let orig_obj = offset + 3.0 * f64::from(x0)
                                        - 5.0 * f64::from(x1)
                                        + 4.0 * f64::from(x2)
                                        + mip.vars[3].obj * x3;
                                    let min_obj = to_min_obj(sense, orig_obj);
                                    pts.push((
                                        [f64::from(x0), f64::from(x1), f64::from(x2), x3],
                                        min_obj,
                                    ));
                                }
                            }
                        }
                    }

                    let mut unique_objs: Vec<f64> = pts.iter().map(|p| p.1).collect();
                    unique_objs.sort_by(f64::total_cmp);
                    unique_objs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

                    for &inc_min in &unique_objs {
                        let cutoff = ObjCutoff::from_incumbent(inc_min, lattice, is_int).unwrap_or(
                            ObjCutoff {
                                inc_min_obj: inc_min,
                                cutoff_rhs: inc_min,
                            },
                        );
                        let mut lb = lp.col_lb.clone();
                        let mut ub = lp.col_ub.clone();
                        let out = model.sweep(
                            &mip,
                            cutoff,
                            (&mut lb, &mut ub),
                            ObjSweepOpts {
                                touched_from_root: None,
                                can_use_root_span_break: true,
                                max_terms: usize::MAX,
                            },
                            |_, _, _, _| {},
                        );
                        let has_strictly_better = pts.iter().any(|p| p.1 < inc_min - 1e-7);
                        if out.result == ObjSweepResult::CutoffPruned {
                            assert!(
                                !has_strictly_better,
                                "sense={sense:?} offset={offset} cont={has_cont} inc={inc_min}: pruned strictly better feasible point!"
                            );
                        } else {
                            for (x, min_obj) in &pts {
                                if *min_obj < inc_min - 1e-7 {
                                    for j in 0..4 {
                                        assert!(
                                            x[j] >= lb[j] - 1e-7 && x[j] <= ub[j] + 1e-7,
                                            "sense={sense:?} offset={offset} cont={has_cont} inc={inc_min}: cut off strictly better point x={x:?} obj={min_obj} with [{lb:?}, {ub:?}]"
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Box whose minimum objective is already >= inc_min (integral) or > inc_min (cont)
                    // MUST be pruned!
                    let best_box_min = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                    let tight_inc = if !has_cont {
                        best_box_min
                    } else {
                        best_box_min - 0.1
                    };
                    let cutoff_prune = ObjCutoff::from_incumbent(tight_inc, lattice, is_int)
                        .unwrap_or(ObjCutoff {
                            inc_min_obj: tight_inc,
                            cutoff_rhs: tight_inc,
                        });
                    // Fix box to the worst point so every point in the box has obj >= best_box_min.
                    let worst = pts
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|p| p.0)
                        .unwrap_or([0.0; 4]);
                    let mut lb_w = worst.to_vec();
                    let mut ub_w = worst.to_vec();
                    let out_w = model.sweep(
                        &mip,
                        cutoff_prune,
                        (&mut lb_w, &mut ub_w),
                        ObjSweepOpts {
                            touched_from_root: None,
                            can_use_root_span_break: false,
                            max_terms: usize::MAX,
                        },
                        |_, _, _, _| {},
                    );
                    assert_eq!(out_w.result, ObjSweepResult::CutoffPruned);
                }
            }
        }
    }
}
