//! Lightweight row bound propagation with undo trail for LP-guided diving.

use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::row_activity::{RowActivity, implied_var_bounds, scan};
use crate::search::heuristics::FEAS_TOL;
use std::collections::VecDeque;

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
        let act = scan::<false>(&lp.row_cols[start..end], &lp.row_vals[start..end], lb, ub);
        let RowActivity {
            fin_min,
            fin_max,
            inf_min,
            inf_max,
        } = act;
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
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(reduced.vars[j].var_type, act, lhs, rhs, a, lb[j], ub[j])
            {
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
