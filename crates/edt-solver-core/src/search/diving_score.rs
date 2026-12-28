//! Variable scoring and batch-size selection for LP-guided diving heuristics.

use super::{DIVE_MODE_COEFF_LOCK, DIVE_MODE_GUIDED, DIVE_MODE_VECTORLENGTH};
use crate::problem::VarType;
use crate::search::heuristics::{HeurCtx, INT_TOL};

#[inline]
fn score_vectorlength_var(
    ctx: &HeurCtx<'_>,
    j: usize,
    fl: f64,
    cl: f64,
    frac_down: f64,
    frac_up: f64,
) -> (f64, f64) {
    let col_nnz = ctx.lp.col_starts[j + 1].saturating_sub(ctx.lp.col_starts[j]);
    let denom = (col_nnz + 1) as f64;
    let score_down = ((f64::from(ctx.down_locks[j]) + 1.0) / denom) * (frac_down + 0.05);
    let score_up = ((f64::from(ctx.up_locks[j]) + 1.0) / denom) * (frac_up + 0.05);
    match score_down.total_cmp(&score_up) {
        std::cmp::Ordering::Less => (fl, score_down),
        std::cmp::Ordering::Greater => (cl, score_up),
        std::cmp::Ordering::Equal => {
            if ctx.lp.obj[j] >= 0.0 {
                (fl, score_down)
            } else {
                (cl, score_up)
            }
        }
    }
}

#[inline]
fn score_guided_var(
    ctx: &HeurCtx<'_>,
    j: usize,
    x: f64,
    bounds: (f64, f64),
    inc_orig_sol: Option<&[f64]>,
) -> (f64, f64) {
    let (fl, cl) = (x.floor(), x.ceil());
    let (frac_down, frac_up) = (x - fl, cl - x);
    let min_frac = frac_down.min(frac_up);
    if let Some(inc) = inc_orig_sol {
        let orig_j = ctx.map.reduced_to_orig[j];
        if orig_j < inc.len() {
            let inc_val = inc[orig_j].round();
            if inc_val >= bounds.0 - 1e-9 && inc_val <= bounds.1 + 1e-9 {
                let target = if inc_val <= x { fl } else { cl };
                return (target, (x - inc_val).abs());
            }
        }
        return (if frac_down <= frac_up { fl } else { cl }, min_frac + 1.0);
    }
    (if frac_down <= frac_up { fl } else { cl }, min_frac)
}

pub(super) fn collect_dive_fracs(
    ctx: &HeurCtx<'_>,
    cur_primal: &[f64],
    dive_bounds: (&[f64], &[f64]),
    mode: u8,
    inc_orig_sol: Option<&[f64]>,
    fracs: &mut Vec<(usize, f64, f64)>,
) {
    let (dive_lb, dive_ub) = dive_bounds;
    fracs.clear();
    for j in 0..ctx.reduced.num_vars() {
        if !matches!(
            ctx.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let x = cur_primal[j];
        let (fl, cl) = (x.floor(), x.ceil());
        let (frac_down, frac_up) = (x - fl, cl - x);
        let min_frac = frac_down.min(frac_up);
        if min_frac <= INT_TOL {
            continue;
        }
        let (target, score) = match mode {
            0 => (if frac_down <= frac_up { fl } else { cl }, min_frac),
            1 => match ctx.up_locks[j].cmp(&ctx.down_locks[j]) {
                std::cmp::Ordering::Less => {
                    (cl, frac_up * (1.0 + 0.1 * f64::from(ctx.up_locks[j])))
                }
                std::cmp::Ordering::Greater => {
                    (fl, frac_down * (1.0 + 0.1 * f64::from(ctx.down_locks[j])))
                }
                std::cmp::Ordering::Equal => {
                    (if frac_down <= frac_up { fl } else { cl }, min_frac * 1.5)
                }
            },
            2 => {
                if ctx.lp.obj[j] > 1e-9 {
                    (fl, frac_down)
                } else if ctx.lp.obj[j] < -1e-9 {
                    (cl, frac_up)
                } else {
                    (if frac_down <= frac_up { fl } else { cl }, min_frac + 0.25)
                }
            }
            DIVE_MODE_COEFF_LOCK => match ctx.up_locks[j].cmp(&ctx.down_locks[j]) {
                std::cmp::Ordering::Less => (cl, f64::from(ctx.up_locks[j]) + frac_up),
                std::cmp::Ordering::Greater => (fl, f64::from(ctx.down_locks[j]) + frac_down),
                std::cmp::Ordering::Equal => {
                    if frac_down <= frac_up {
                        (fl, f64::from(ctx.down_locks[j]) + frac_down)
                    } else {
                        (cl, f64::from(ctx.up_locks[j]) + frac_up)
                    }
                }
            },
            DIVE_MODE_VECTORLENGTH => score_vectorlength_var(ctx, j, fl, cl, frac_down, frac_up),
            DIVE_MODE_GUIDED => score_guided_var(ctx, j, x, (dive_lb[j], dive_ub[j]), inc_orig_sol),
            _ => {
                if frac_down >= 0.15 {
                    (cl, frac_up)
                } else {
                    (fl, frac_down + 0.2)
                }
            }
        };
        fracs.push((j, target.clamp(dive_lb[j], dive_ub[j]), score));
    }
    fracs.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
}

#[inline]
pub(super) fn choose_dive_batch_size(
    mode: u8,
    single_var_mode: bool,
    fracs: &[(usize, f64, f64)],
) -> usize {
    if mode == DIVE_MODE_COEFF_LOCK {
        if single_var_mode {
            return 1;
        }
        let zero_locks = fracs.iter().take(8).take_while(|f| f.2 < 1.0).count();
        return zero_locks.max(1);
    }
    if single_var_mode {
        1
    } else if mode == DIVE_MODE_GUIDED {
        (fracs.len() / 16).clamp(1, 8)
    } else {
        (fracs.len() / 12).clamp(1, 16)
    }
}
