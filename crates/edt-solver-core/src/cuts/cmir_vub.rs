use crate::cuts::VubInfo;
use crate::cuts::pool::{CutContext, DenseAcc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundSubMode {
    TighterSlack,
    ForceAll,
    PositiveVubSlack,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BoundSubResult {
    pub(super) agg_rhs: f64,
    pub(super) has_unsub_tight_side: bool,
    pub(super) has_tight_pos_vub: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct VubSlackTerm {
    pub(super) cont_col: usize,
    pub(super) vub: VubInfo,
    pub(super) neg_slack_coeff: f64,
}

pub(super) fn apply_bound_sub_mode(
    ctx: &CutContext<'_>,
    row: &DenseAcc,
    cur_rhs: f64,
    mode: BoundSubMode,
    agg: &mut DenseAcc,
    vub_slacks: &mut Vec<VubSlackTerm>,
) -> BoundSubResult {
    let lp = ctx.lp;
    agg.clear();
    vub_slacks.clear();
    let mut agg_rhs = cur_rhs;
    let mut has_unsub_tight_side = false;
    let mut has_tight_pos_vub = false;

    for &c in &row.idx {
        let a = row.vals[c];
        if a == 0.0 {
            continue;
        }
        if !ctx.is_int[c] {
            if a > 1e-9
                && let Some(vlb) = ctx.vlbs.get(c).copied().flatten()
            {
                let vlb_val = vlb.coeff * ctx.primal[vlb.bin_col] + vlb.const_lb;
                let vlb_slack = ctx.primal[c] - vlb_val;
                let lb_slack = if lp.col_lb[c].is_finite() {
                    ctx.primal[c] - lp.col_lb[c]
                } else {
                    f64::INFINITY
                };
                let sub_vlb = match mode {
                    BoundSubMode::TighterSlack => {
                        let sub = vlb_slack <= lb_slack + 1e-6;
                        if !sub {
                            has_unsub_tight_side = true;
                        }
                        sub
                    }
                    BoundSubMode::ForceAll => true,
                    BoundSubMode::PositiveVubSlack => false,
                };
                if sub_vlb {
                    let shift = a * vlb.const_lb;
                    let bin_coeff = a * vlb.coeff;
                    agg_rhs -= shift;
                    agg_rhs += 2.0 * f64::EPSILON * (agg_rhs.abs() + shift.abs() + bin_coeff.abs());
                    agg.add(vlb.bin_col, bin_coeff);
                    continue;
                }
            }
            if let Some(vub) = ctx.vubs[c] {
                let vub_slack = vub.coeff * ctx.primal[vub.bin_col] + vub.const_ub - ctx.primal[c];
                let lb_slack = if lp.col_lb[c].is_finite() {
                    ctx.primal[c] - lp.col_lb[c]
                } else {
                    f64::INFINITY
                };
                if a > 1e-9 && vub_slack + 1e-6 < lb_slack {
                    has_tight_pos_vub = true;
                }
                let should_sub = if a < -1e-9 {
                    match mode {
                        BoundSubMode::TighterSlack => {
                            let sub = vub_slack <= lb_slack + 1e-6;
                            if !sub {
                                has_unsub_tight_side = true;
                            }
                            sub
                        }
                        BoundSubMode::ForceAll | BoundSubMode::PositiveVubSlack => true,
                    }
                } else if a > 1e-9 && mode == BoundSubMode::PositiveVubSlack {
                    vub_slack + 1e-6 < lb_slack
                } else {
                    false
                };
                if should_sub {
                    agg_rhs -= a * vub.const_ub;
                    agg.add(vub.bin_col, a * vub.coeff);
                    if a > 1e-9 {
                        vub_slacks.push(VubSlackTerm {
                            cont_col: c,
                            vub,
                            neg_slack_coeff: -a,
                        });
                    }
                    continue;
                }
            }
        }
        agg.add(c, a);
    }

    BoundSubResult {
        agg_rhs,
        has_unsub_tight_side,
        has_tight_pos_vub,
    }
}
