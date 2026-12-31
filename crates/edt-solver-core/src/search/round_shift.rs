//! Sequential activity-guided shifted rounding for LP primal candidates.

use super::HeurCtx;

/// Rounds fractional integer variables sequentially, tracking row activities so
/// each rounding decision minimizes constraint violation (with objective tie-break).
pub(super) fn round_activity_shifted(
    ctx: &HeurCtx<'_>,
    base_cand: &[f64],
    frac_ints: &[usize],
    cand: &mut [f64],
) -> Vec<f64> {
    let mut act = vec![0.0_f64; ctx.lp.num_rows];
    for (r, slot) in act.iter_mut().enumerate() {
        let (s, e) = (ctx.lp.row_starts[r], ctx.lp.row_starts[r + 1]);
        let mut sum = 0.0_f64;
        for (&c, &a) in ctx.lp.row_cols[s..e]
            .iter()
            .zip(ctx.lp.row_vals[s..e].iter())
        {
            sum += a * base_cand[c];
        }
        *slot = sum;
    }
    let mut order: Vec<usize> = frac_ints.to_vec();
    order.sort_by(|&a, &b| {
        ctx.up_locks[a]
            .min(ctx.down_locks[a])
            .cmp(&ctx.up_locks[b].min(ctx.down_locks[b]))
            .then_with(|| {
                (base_cand[a] - base_cand[a].round())
                    .abs()
                    .total_cmp(&(base_cand[b] - base_cand[b].round()).abs())
            })
            .then_with(|| a.cmp(&b))
    });
    for &j in &order {
        let x = base_cand[j];
        let fl = x.floor().clamp(ctx.cur_lb[j], ctx.cur_ub[j]);
        let cl = x.ceil().clamp(ctx.cur_lb[j], ctx.cur_ub[j]);
        let chosen = if (cl - fl).abs() <= 1e-9 {
            fl
        } else {
            let (mut v_fl, mut v_cl) = (0.0_f64, 0.0_f64);
            let (cs, ce) = (ctx.lp.col_starts[j], ctx.lp.col_starts[j + 1]);
            for (&r, &a) in ctx.lp.col_rows[cs..ce]
                .iter()
                .zip(ctx.lp.col_vals[cs..ce].iter())
            {
                let a_fl = act[r] + a * (fl - x);
                let a_cl = act[r] + a * (cl - x);
                v_fl += (ctx.lp.row_lhs[r] - a_fl).max(0.0) + (a_fl - ctx.lp.row_rhs[r]).max(0.0);
                v_cl += (ctx.lp.row_lhs[r] - a_cl).max(0.0) + (a_cl - ctx.lp.row_rhs[r]).max(0.0);
            }
            if v_fl + 1e-7 < v_cl {
                fl
            } else if v_cl + 1e-7 < v_fl {
                cl
            } else if ctx.lp.obj[j] * (fl - cl) <= 0.0 {
                fl
            } else {
                cl
            }
        };
        cand[j] = chosen;
        let delta = chosen - x;
        let (cs, ce) = (ctx.lp.col_starts[j], ctx.lp.col_starts[j + 1]);
        for (&r, &a) in ctx.lp.col_rows[cs..ce]
            .iter()
            .zip(ctx.lp.col_vals[cs..ce].iter())
        {
            act[r] += a * delta;
        }
    }
    frac_ints.iter().map(|&j| cand[j]).collect()
}
