//! Name-free FBBT fixpoint + residual sub-MIP lifting for common-target block assignments.

use crate::budget::Budget;
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType};
use crate::search::heuristics::verify_original_solution;
use crate::search::target_reform_detect::{CommonTargetModel, is_integer_col};
use crate::search::target_reform_enum::BlockPattern;
use crate::solve::{SolveConfig, solve_mip};
use crate::toggles::{Component, SolverToggles};

const FBBT_MAX_PASSES: usize = 64;
const LIFT_SUBMIP_WORK_CAP: u64 = 2_000_000;
const LIFT_SUBMIP_TIME_CAP_S: f64 = 3.0;

struct RowActivity {
    min_act: f64,
    max_act: f64,
    inf_min: usize,
    inf_max: usize,
}

fn compute_row_activity(row: &ConstraintRow, lb: &[f64], ub: &[f64]) -> RowActivity {
    let mut min_act = 0.0_f64;
    let mut max_act = 0.0_f64;
    let mut inf_min = 0usize;
    let mut inf_max = 0usize;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        let j = col.as_usize();
        if a > 0.0 {
            if lb[j].is_finite() {
                min_act += a * lb[j];
            } else {
                inf_min += 1;
            }
            if ub[j].is_finite() {
                max_act += a * ub[j];
            } else {
                inf_max += 1;
            }
        } else if a < 0.0 {
            if ub[j].is_finite() {
                min_act += a * ub[j];
            } else {
                inf_min += 1;
            }
            if lb[j].is_finite() {
                max_act += a * lb[j];
            } else {
                inf_max += 1;
            }
        }
    }
    RowActivity {
        min_act,
        max_act,
        inf_min,
        inf_max,
    }
}

fn tighten_from_rhs(
    row: &ConstraintRow,
    act: &RowActivity,
    lb: &mut [f64],
    ub: &mut [f64],
    is_int: &[bool],
) -> Option<bool> {
    let mut changed = false;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let j = col.as_usize();
        let min_without = if a > 0.0 {
            if lb[j].is_finite() {
                if act.inf_min > 0 {
                    continue;
                }
                act.min_act - a * lb[j]
            } else {
                act.min_act
            }
        } else if ub[j].is_finite() {
            if act.inf_min > 0 {
                continue;
            }
            act.min_act - a * ub[j]
        } else {
            act.min_act
        };
        let rem = row.rhs - min_without;
        if a > 0.0 {
            let mut new_ub = rem / a;
            if is_int[j] {
                new_ub = (new_ub + 1e-7).floor();
            }
            if new_ub < ub[j] - 1e-9 {
                ub[j] = new_ub;
                changed = true;
                if lb[j] > ub[j] + 1e-6 {
                    return None;
                }
            }
        } else {
            let mut new_lb = rem / a;
            if is_int[j] {
                new_lb = (new_lb - 1e-7).ceil();
            }
            if new_lb > lb[j] + 1e-9 {
                lb[j] = new_lb;
                changed = true;
                if lb[j] > ub[j] + 1e-6 {
                    return None;
                }
            }
        }
    }
    Some(changed)
}

fn tighten_from_lhs(
    row: &ConstraintRow,
    act: &RowActivity,
    lb: &mut [f64],
    ub: &mut [f64],
    is_int: &[bool],
) -> Option<bool> {
    let mut changed = false;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let j = col.as_usize();
        let max_without = if a > 0.0 {
            if ub[j].is_finite() {
                if act.inf_max > 0 {
                    continue;
                }
                act.max_act - a * ub[j]
            } else {
                act.max_act
            }
        } else if lb[j].is_finite() {
            if act.inf_max > 0 {
                continue;
            }
            act.max_act - a * lb[j]
        } else {
            act.max_act
        };
        let rem = row.lhs - max_without;
        if a > 0.0 {
            let mut new_lb = rem / a;
            if is_int[j] {
                new_lb = (new_lb - 1e-7).ceil();
            }
            if new_lb > lb[j] + 1e-9 {
                lb[j] = new_lb;
                changed = true;
                if lb[j] > ub[j] + 1e-6 {
                    return None;
                }
            }
        } else {
            let mut new_ub = rem / a;
            if is_int[j] {
                new_ub = (new_ub + 1e-7).floor();
            }
            if new_ub < ub[j] - 1e-9 {
                ub[j] = new_ub;
                changed = true;
                if lb[j] > ub[j] + 1e-6 {
                    return None;
                }
            }
        }
    }
    Some(changed)
}

fn run_fast_fbbt_fixpoint(prob: &mut MipProblem, budget: Budget) -> bool {
    let n = prob.num_vars();
    let mut lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
    let mut ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
    let is_int: Vec<bool> = prob.vars.iter().map(is_integer_col).collect();

    let mut work_acc = 0_u64;
    for _pass in 0..FBBT_MAX_PASSES {
        if budget.is_stopped() {
            break;
        }
        let mut changed = false;
        for row in &prob.rows {
            if row.sense == RowSense::Free || row.cols.is_empty() {
                continue;
            }
            work_acc += row.cols.len() as u64;
            let has_rhs = matches!(row.sense, RowSense::Le | RowSense::Eq)
                || (row.sense == RowSense::Ge && row.rhs.is_finite());
            let has_lhs = matches!(row.sense, RowSense::Ge | RowSense::Eq)
                || (row.sense == RowSense::Le && row.lhs.is_finite());
            let act = compute_row_activity(row, &lb, &ub);

            if (has_rhs && act.inf_min == 0 && act.min_act > row.rhs + 1e-6)
                || (has_lhs && act.inf_max == 0 && act.max_act < row.lhs - 1e-6)
            {
                crate::work::add(work_acc);
                return false;
            }
            if has_rhs && act.inf_min <= 1 {
                let Some(c) = tighten_from_rhs(row, &act, &mut lb, &mut ub, &is_int) else {
                    crate::work::add(work_acc);
                    return false;
                };
                changed |= c;
            }
            if has_lhs && act.inf_max <= 1 {
                let Some(c) = tighten_from_lhs(row, &act, &mut lb, &mut ub, &is_int) else {
                    crate::work::add(work_acc);
                    return false;
                };
                changed |= c;
            }
        }
        if work_acc >= 4096 {
            crate::work::add(work_acc);
            work_acc = 0;
        }
        if !changed {
            break;
        }
    }
    if work_acc > 0 {
        crate::work::add(work_acc);
    }
    for j in 0..n {
        if lb[j] > ub[j] + 1e-6 {
            return false;
        }
        if lb[j] > ub[j] {
            let mid = f64::midpoint(lb[j], ub[j]);
            lb[j] = mid;
            ub[j] = mid;
        }
        prob.vars[j].lb = lb[j];
        prob.vars[j].ub = ub[j];
    }
    true
}

/// Name-free lifting of a block pattern assignment `(target, chosen_masks)` to a verified full-space solution.
#[must_use]
pub fn lift_block_assignment_to_original(
    prob: &MipProblem,
    model: &CommonTargetModel,
    target: i64,
    chosen_masks: &[BlockPattern],
    toggles: &SolverToggles,
    seed: u64,
    budget: Budget,
) -> Option<Vec<f64>> {
    if chosen_masks.len() != model.blocks.len() || budget.is_stopped() {
        return None;
    }
    let mut residual = prob.clone();
    let t_f = target as f64;
    if t_f < residual.vars[model.target_col].lb - 1e-9
        || t_f > residual.vars[model.target_col].ub + 1e-9
    {
        return None;
    }
    residual.vars[model.target_col].lb = t_f;
    residual.vars[model.target_col].ub = t_f;

    for (blk, &pat) in model.blocks.iter().zip(chosen_masks.iter()) {
        for (loc, &col) in blk.cols.iter().enumerate() {
            let v = if ((pat.mask >> loc) & 1) != 0 {
                1.0
            } else {
                0.0
            };
            if v < residual.vars[col].lb - 1e-9 || v > residual.vars[col].ub + 1e-9 {
                return None;
            }
            residual.vars[col].lb = v;
            residual.vars[col].ub = v;
        }
    }

    if !run_fast_fbbt_fixpoint(&mut residual, budget) {
        return None;
    }

    let mut cand = Vec::with_capacity(residual.num_vars());
    for var in &residual.vars {
        let is_int = matches!(var.var_type, VarType::Binary | VarType::Integer);
        let val = if (var.ub - var.lb).abs() <= 1e-9 {
            if is_int { var.lb.round() } else { var.lb }
        } else if var.lb <= 0.0 && 0.0 <= var.ub {
            0.0
        } else if var.lb.is_finite() {
            if is_int { var.lb.ceil() } else { var.lb }
        } else if var.ub.is_finite() {
            if is_int { var.ub.floor() } else { var.ub }
        } else {
            0.0
        };
        cand.push(val);
    }
    if verify_original_solution(prob, &cand).is_some() {
        return Some(cand);
    }

    if budget.is_stopped() {
        return None;
    }
    let rem_work = match budget.work_limit() {
        Some(lim) => {
            let r = lim.saturating_sub(crate::work::current());
            if r == 0 {
                return None;
            }
            r.min(LIFT_SUBMIP_WORK_CAP)
        }
        None => LIFT_SUBMIP_WORK_CAP,
    };
    let rem_s = budget.remaining_secs();
    if !budget.is_deterministic() && rem_s <= 0.05 {
        return None;
    }

    let mut child_toggles = toggles.without_tree_cuts();
    child_toggles.disable(Component::TargetReform);
    child_toggles.disable(Component::AssignmentPricing);
    child_toggles.disable(Component::SeparatorDecomp);
    child_toggles.disable(Component::BlockProjection);

    let child_cfg = SolveConfig {
        time_limit_s: if budget.is_deterministic() {
            60.0
        } else {
            rem_s.min(LIFT_SUBMIP_TIME_CAP_S)
        },
        threads: 1,
        seed: seed.wrapping_add(0x517C_C1B7),
        deterministic: budget.is_deterministic(),
        work_limit: Some(rem_work),
        toggles: child_toggles,
        ..SolveConfig::default()
    };
    let out = solve_mip(&residual, &child_cfg);
    crate::work::add(out.stats.work_units);

    let sol = out.solution?;
    verify_original_solution(prob, &sol.values)?;
    Some(sol.values)
}
