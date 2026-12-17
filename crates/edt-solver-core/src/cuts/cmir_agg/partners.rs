//! Per-round index for greedy aggregation on dense continuous columns.
use super::{
    AggPrecomp, CutContext, LpProblem, MAX_AGG_ROW_LEN, MAX_COL_DEGREE_SCAN, eligible_partner_rhs,
    is_eq_row,
};

impl AggPrecomp {
    // Tight sides are fixed for this separation round. Multiplier magnitude and
    // used rows depend on the aggregation chain and must still be checked live.
    pub(super) fn index_dense_columns(&mut self, ctx: &CutContext<'_>) {
        let lp = ctx.lp;
        for c in 0..lp.num_cols {
            let range = lp.col_starts[c]..lp.col_starts[c + 1];
            if ctx.is_int[c] || range.len() <= MAX_COL_DEGREE_SCAN {
                continue;
            }
            for negative in [false, true] {
                let mut positions = Vec::new();
                for pos in range.clone() {
                    let r = lp.col_rows[pos];
                    let coeff = lp.col_vals[pos];
                    if r >= ctx.orig_num_rows
                        || coeff.abs() <= 1e-9
                        || lp.row_starts[r + 1] - lp.row_starts[r] > MAX_AGG_ROW_LEN
                    {
                        continue;
                    }
                    // sign(-a / coeff) selects the permissible side.
                    let sign = if negative == coeff.is_sign_negative() {
                        -1.0
                    } else {
                        1.0
                    };
                    if eligible_partner_rhs(lp, self, r, sign, true).is_some() {
                        positions.push(pos);
                    }
                }
                // Preserve CSC order for equal priorities.
                positions.sort_by_key(|&pos| {
                    let r = lp.col_rows[pos];
                    partner_priority(lp.row_starts[r + 1] - lp.row_starts[r], is_eq_row(lp, r))
                });
                self.partners.insert((c, negative), positions);
            }
        }
    }

    pub(super) fn partner_positions(&self, lp: &LpProblem, c: usize, a: f64) -> Option<&[usize]> {
        if lp.col_starts[c + 1] - lp.col_starts[c] <= MAX_COL_DEGREE_SCAN {
            return None;
        }
        self.partners
            .get(&(c, a.is_sign_negative()))
            .map(Vec::as_slice)
    }
}

pub(super) fn partner_priority(len: usize, is_eq: bool) -> usize {
    if is_eq { len } else { len + 16 }
}
