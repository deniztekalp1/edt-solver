//! Lightweight row bound propagation with undo trail for LP-guided diving.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::heuristics::FEAS_TOL;
use std::collections::VecDeque;

#[inline]
fn improved_bounds(nl: f64, nu: f64, cur_l: f64, cur_u: f64) -> (bool, bool) {
    let imp_l = nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + 1e-7 * (1.0 + cur_l.abs()));
    let imp_u = nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - 1e-7 * (1.0 + cur_u.abs()));
    (imp_l, imp_u)
}

#[inline]
fn act_without(fin_sum: f64, inf_cnt: u32, term: f64) -> Option<f64> {
    if term.is_finite() {
        (inf_cnt == 0).then_some(fin_sum - term)
    } else {
        (inf_cnt == 1).then_some(fin_sum)
    }
}

pub(super) struct DivePropWork {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
}

impl DivePropWork {
    pub(super) fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            in_queue: vec![false; num_rows],
        }
    }

    pub(super) fn propagate_with_undo(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        seed_cols: &[usize],
        bounds: (&mut [f64], &mut [f64]),
        undo: &mut Vec<(usize, f64, f64)>,
        max_pops: usize,
    ) -> bool {
        let (lb, ub) = bounds;
        self.queue.clear();
        for &c in seed_cols {
            for &r in &lp.col_rows[lp.col_starts[c]..lp.col_starts[c + 1]] {
                if !self.in_queue[r] {
                    self.in_queue[r] = true;
                    self.queue.push_back(r);
                }
            }
        }

        let mut pops = 0usize;
        let mut ok = true;
        while let Some(i) = self.queue.pop_front() {
            self.in_queue[i] = false;
            pops += 1;
            if pops > max_pops {
                break;
            }
            if !self.propagate_row(reduced, lp, i, (lb, ub), undo) {
                ok = false;
                break;
            }
        }
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        ok
    }

    fn propagate_row(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        i: usize,
        bounds: (&mut [f64], &mut [f64]),
        undo: &mut Vec<(usize, f64, f64)>,
    ) -> bool {
        let (lb, ub) = bounds;
        let start = lp.row_starts[i];
        let end = lp.row_starts[i + 1];
        let (mut fin_min, mut fin_max) = (0.0_f64, 0.0_f64);
        let (mut inf_min, mut inf_max) = (0u32, 0u32);

        for pos in start..end {
            let (j, a) = (lp.row_cols[pos], lp.row_vals[pos]);
            let (tmin, tmax) = if a > 0.0 {
                (a * lb[j], a * ub[j])
            } else {
                (a * ub[j], a * lb[j])
            };
            if tmin.is_finite() {
                fin_min += tmin;
            } else {
                inf_min += 1;
            }
            if tmax.is_finite() {
                fin_max += tmax;
            } else {
                inf_max += 1;
            }
        }
        let (lhs, rhs) = (lp.row_lhs[i], lp.row_rhs[i]);
        if (inf_min == 0 && fin_min > rhs + FEAS_TOL) || (inf_max == 0 && fin_max < lhs - FEAS_TOL)
        {
            return false;
        }
        if inf_min > 1 && inf_max > 1 {
            return true;
        }

        for pos in start..end {
            let (j, a) = (lp.row_cols[pos], lp.row_vals[pos]);
            if a.abs() <= 1e-9 {
                continue;
            }
            let (mut nl, mut nu) = (lb[j], ub[j]);
            if rhs.is_finite()
                && let Some(mwo) = act_without(
                    fin_min,
                    inf_min,
                    if a > 0.0 { a * lb[j] } else { a * ub[j] },
                )
            {
                let b = (rhs - mwo) / a;
                if b.is_finite() && b.abs() <= 1e14 {
                    if a > 0.0 {
                        nu = nu.min(b);
                    } else {
                        nl = nl.max(b);
                    }
                }
            }
            if lhs.is_finite()
                && let Some(mwo) = act_without(
                    fin_max,
                    inf_max,
                    if a > 0.0 { a * ub[j] } else { a * lb[j] },
                )
            {
                let b = (lhs - mwo) / a;
                if b.is_finite() && b.abs() <= 1e14 {
                    if a > 0.0 {
                        nl = nl.max(b);
                    } else {
                        nu = nu.min(b);
                    }
                }
            }
            if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                if nl.is_finite() && nl > lb[j] + 1e-9 {
                    nl = (nl - 1e-7).ceil();
                }
                if nu.is_finite() && nu < ub[j] - 1e-9 {
                    nu = (nu + 1e-7).floor();
                }
            }
            let (imp_l, imp_u) = improved_bounds(nl, nu, lb[j], ub[j]);
            if imp_l || imp_u {
                let eff_l = if imp_l { nl } else { lb[j] };
                let eff_u = if imp_u { nu } else { ub[j] };
                if eff_l > eff_u + 1e-9 {
                    return false;
                }
                undo.push((j, lb[j], ub[j]));
                lb[j] = eff_l;
                ub[j] = eff_u;
                for &r2 in &lp.col_rows[lp.col_starts[j]..lp.col_starts[j + 1]] {
                    if r2 != i && !self.in_queue[r2] {
                        self.in_queue[r2] = true;
                        self.queue.push_back(r2);
                    }
                }
            }
        }
        true
    }
}
