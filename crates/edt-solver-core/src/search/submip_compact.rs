use crate::index::ColIdx;
use crate::problem::{ConstraintRow, MipProblem, VarType, Variable};
use crate::search::BOUND_TOL;
use crate::stats::HeurOutcome;

const PROP_MAX_PASSES: usize = 6;
const PROP_ACT_LIMIT: f64 = 1e12;
const PROP_FEAS_TOL: f64 = 1e-5;

#[derive(Clone, Copy)]
pub(in crate::search::submip) struct CompactPropBudget {
    pub(in crate::search::submip) max_passes: usize,
    pub(in crate::search::submip) max_entry_visits: usize,
}

impl CompactPropBudget {
    pub(in crate::search::submip) const STANDARD: Self = Self {
        max_passes: PROP_MAX_PASSES,
        max_entry_visits: usize::MAX,
    };
}

pub(in crate::search) struct CompactSubMip {
    pub(in crate::search) mip: MipProblem,
    pub(in crate::search::submip) sub_to_red: Vec<usize>,
    pub(in crate::search::submip) fixed_vals: Vec<f64>,
}

impl CompactSubMip {
    pub(in crate::search) fn expand(&self, sub_sol: &[f64]) -> Vec<f64> {
        let mut out = self.fixed_vals.clone();
        for (&red_j, &val) in self.sub_to_red.iter().zip(sub_sol.iter()) {
            out[red_j] = val;
        }
        out
    }
}

#[inline]
fn apply_tighten_ub(is_int: bool, lb: f64, ub: &mut f64, cand: f64) -> Option<bool> {
    let b = if is_int { (cand + 1e-6).floor() } else { cand };
    if b < lb - PROP_FEAS_TOL {
        return None;
    }
    let b = b.max(lb);
    let fixes = b - lb <= BOUND_TOL;
    let signif = !ub.is_finite() || (*ub - b) > 1e-4 * (1.0 + ub.abs());
    if b < *ub - 1e-7 && (fixes || is_int || signif) {
        *ub = b;
        Some(true)
    } else {
        Some(false)
    }
}

#[inline]
fn apply_tighten_lb(is_int: bool, lb: &mut f64, ub: f64, cand: f64) -> Option<bool> {
    let b = if is_int { (cand - 1e-6).ceil() } else { cand };
    if b > ub + PROP_FEAS_TOL {
        return None;
    }
    let b = b.min(ub);
    let fixes = ub - b <= BOUND_TOL;
    let signif = !lb.is_finite() || (b - *lb) > 1e-4 * (1.0 + lb.abs());
    if b > *lb + 1e-7 && (fixes || is_int || signif) {
        *lb = b;
        Some(true)
    } else {
        Some(false)
    }
}

fn row_activity_bounds(row: &ConstraintRow, lb: &[f64], ub: &[f64]) -> (f64, usize, f64, usize) {
    let (mut min_act, mut max_act, mut min_inf, mut max_inf) = (0.0_f64, 0.0_f64, 0usize, 0usize);
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a.abs() <= 1e-12 {
            continue;
        }
        let c = col.as_usize();
        let (lo_x, hi_x) = if a > 0.0 {
            (lb[c], ub[c])
        } else {
            (ub[c], lb[c])
        };
        if lo_x.is_finite() {
            min_act += a * lo_x;
        } else {
            min_inf += 1;
        }
        if hi_x.is_finite() {
            max_act += a * hi_x;
        } else {
            max_inf += 1;
        }
    }
    (min_act, min_inf, max_act, max_inf)
}

#[derive(Clone, Copy)]
struct SideProp {
    bound: f64,
    act: f64,
    inf_cnt: usize,
    is_rhs: bool,
}

fn tighten_from_side(
    row: &ConstraintRow,
    is_int: &[bool],
    lb: &mut [f64],
    ub: &mut [f64],
    side: SideProp,
) -> Option<usize> {
    if !side.bound.is_finite()
        || side.inf_cnt > 1
        || !side.act.is_finite()
        || side.act.abs() > PROP_ACT_LIMIT
        || side.bound.abs() > PROP_ACT_LIMIT
    {
        return Some(0);
    }
    let mut changed = 0usize;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a.abs() <= 1e-9 {
            continue;
        }
        let c = col.as_usize();
        if ub[c] - lb[c] <= BOUND_TOL {
            continue;
        }
        let ref_x = if (a > 0.0) == side.is_rhs {
            lb[c]
        } else {
            ub[c]
        };
        let term_inf = !ref_x.is_finite();
        if side.inf_cnt == 1 && !term_inf {
            continue;
        }
        let rest = if term_inf {
            side.act
        } else {
            side.act - a * ref_x
        };
        let cand = (side.bound - rest) / a;
        if !cand.is_finite() {
            continue;
        }
        let tighten_ub = (a > 0.0) == side.is_rhs;
        let res = if tighten_ub {
            apply_tighten_ub(is_int[c], lb[c], &mut ub[c], cand)?
        } else {
            apply_tighten_lb(is_int[c], &mut lb[c], ub[c], cand)?
        };
        if res {
            changed += 1;
        }
    }
    Some(changed)
}

pub(super) fn propagate_submip_bounds(
    reduced: &MipProblem,
    lb: &mut [f64],
    ub: &mut [f64],
    budget: CompactPropBudget,
) -> Result<(), HeurOutcome> {
    let is_int: Vec<bool> = reduced
        .vars
        .iter()
        .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
        .collect();
    let mut entry_visits = 0usize;

    for _pass in 0..budget.max_passes {
        let mut changed = 0usize;
        for row in &reduced.rows {
            if budget.max_entry_visits < usize::MAX {
                let next = entry_visits.saturating_add(row.cols.len());
                if entry_visits >= budget.max_entry_visits || next > budget.max_entry_visits {
                    return Ok(());
                }
                entry_visits = next;
            }
            let (min_act, min_inf, max_act, max_inf) = row_activity_bounds(row, lb, ub);
            if (max_inf == 0 && row.lhs.is_finite() && max_act < row.lhs - PROP_FEAS_TOL)
                || (min_inf == 0 && row.rhs.is_finite() && min_act > row.rhs + PROP_FEAS_TOL)
            {
                return Err(HeurOutcome::Infeasible);
            }
            let rhs_side = SideProp {
                bound: row.rhs,
                act: min_act,
                inf_cnt: min_inf,
                is_rhs: true,
            };
            let Some(rhs_chg) = tighten_from_side(row, &is_int, lb, ub, rhs_side) else {
                return Err(HeurOutcome::Infeasible);
            };
            changed += rhs_chg;
            if rhs_chg == 0 {
                let lhs_side = SideProp {
                    bound: row.lhs,
                    act: max_act,
                    inf_cnt: max_inf,
                    is_rhs: false,
                };
                let Some(lhs_chg) = tighten_from_side(row, &is_int, lb, ub, lhs_side) else {
                    return Err(HeurOutcome::Infeasible);
                };
                changed += lhs_chg;
            }
        }
        if changed == 0 {
            break;
        }
    }
    Ok(())
}

fn build_compact_rows(
    reduced: &MipProblem,
    red_to_sub: &[usize],
    fixed_vals: &[f64],
    prop_lb: &[f64],
    prop_ub: &[f64],
    max_active_rows: usize,
) -> Result<Vec<ConstraintRow>, HeurOutcome> {
    let mut rows = Vec::new();
    let mut remaining = crate::search::submip::MAX_COMPACT_NNZ;
    for row in &reduced.rows {
        let (mut fixed_act, mut rem_min, mut rem_max) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut rem_min_inf, mut rem_max_inf) = (false, false);
        let (mut cols, mut vals) = (Vec::new(), Vec::new());
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let c = col.as_usize();
            let sub_c = red_to_sub[c];
            if sub_c == usize::MAX {
                fixed_act += a * fixed_vals[c];
            } else {
                cols.push(ColIdx(sub_c as u32));
                vals.push(a);
                let (lo_x, hi_x) = if a >= 0.0 {
                    (prop_lb[c], prop_ub[c])
                } else {
                    (prop_ub[c], prop_lb[c])
                };
                if lo_x.is_finite() {
                    rem_min += a * lo_x;
                } else {
                    rem_min_inf = true;
                }
                if hi_x.is_finite() {
                    rem_max += a * hi_x;
                } else {
                    rem_max_inf = true;
                }
            }
        }
        let lhs = if row.lhs.is_finite() {
            row.lhs - fixed_act
        } else {
            f64::NEG_INFINITY
        };
        let rhs = if row.rhs.is_finite() {
            row.rhs - fixed_act
        } else {
            f64::INFINITY
        };
        if cols.is_empty() {
            if (lhs.is_finite() && lhs > PROP_FEAS_TOL) || (rhs.is_finite() && rhs < -PROP_FEAS_TOL)
            {
                return Err(HeurOutcome::Infeasible);
            }
            continue;
        }
        let lhs_red = !lhs.is_finite() || (!rem_min_inf && rem_min >= lhs - 1e-7);
        let rhs_red = !rhs.is_finite() || (!rem_max_inf && rem_max <= rhs + 1e-7);
        if lhs_red && rhs_red {
            continue;
        }
        if rows.len() >= max_active_rows {
            return Err(HeurOutcome::CompactCapExceeded);
        }
        remaining = remaining
            .checked_sub(cols.len())
            .ok_or(HeurOutcome::CompactCapExceeded)?;
        rows.push(ConstraintRow {
            name: row.name.clone(),
            sense: row.sense,
            lhs,
            rhs,
            cols,
            vals,
        });
    }
    Ok(rows)
}

pub(in crate::search) fn build_compact_rins_submip(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_free_vars: usize,
    max_active_rows: usize,
) -> Result<CompactSubMip, HeurOutcome> {
    build_compact_rins_submip_budgeted(
        reduced,
        lb,
        ub,
        max_free_vars,
        max_active_rows,
        CompactPropBudget::STANDARD,
    )
}

pub(in crate::search::submip) fn build_compact_rins_submip_budgeted(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_free_vars: usize,
    max_active_rows: usize,
    budget: CompactPropBudget,
) -> Result<CompactSubMip, HeurOutcome> {
    let (mut prop_lb, mut prop_ub) = (lb.to_vec(), ub.to_vec());
    propagate_submip_bounds(reduced, &mut prop_lb, &mut prop_ub, budget)?;

    let n = reduced.num_vars();
    let (mut red_to_sub, mut sub_to_red, mut fixed_vals) =
        (vec![usize::MAX; n], Vec::new(), vec![0.0_f64; n]);
    let (mut vars, mut obj_offset) = (Vec::new(), reduced.obj_offset);

    for j in 0..n {
        if prop_lb[j].is_finite()
            && prop_ub[j].is_finite()
            && (prop_ub[j] - prop_lb[j]) <= BOUND_TOL
        {
            let v = prop_lb[j];
            fixed_vals[j] = v;
            obj_offset += reduced.vars[j].obj * v;
        } else {
            let sub_j = sub_to_red.len();
            if sub_j >= max_free_vars {
                return Err(HeurOutcome::CompactCapExceeded);
            }
            red_to_sub[j] = sub_j;
            sub_to_red.push(j);
            let orig_v = &reduced.vars[j];
            vars.push(Variable {
                name: orig_v.name.clone(),
                var_type: orig_v.var_type,
                lb: prop_lb[j],
                ub: prop_ub[j],
                obj: orig_v.obj,
            });
        }
    }
    if sub_to_red.is_empty() || !obj_offset.is_finite() {
        return Err(HeurOutcome::SkippedNoDisagreement);
    }

    let rows = build_compact_rows(
        reduced,
        &red_to_sub,
        &fixed_vals,
        &prop_lb,
        &prop_ub,
        max_active_rows,
    )?;
    let mip = MipProblem::new(
        reduced.name.clone(),
        reduced.obj_name.clone(),
        reduced.obj_sense,
        obj_offset,
        vars,
        rows,
    );
    Ok(CompactSubMip {
        mip,
        sub_to_red,
        fixed_vals,
    })
}
