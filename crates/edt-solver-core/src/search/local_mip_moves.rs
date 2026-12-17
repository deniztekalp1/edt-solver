use crate::search::local_mip::LocalMipState;
use crate::search::local_mip_model::{
    COEFF_EPS, HALF_ROW_TOL, HalfRowModel, MAX_VAR_MAG, clamp_bounds, strict_obj_target,
};

const BMS_OBJ_WINDOW: usize = 1_000;
const BMS_UNSAT_ROWS: usize = 10;
const BMS_UNSAT_OPS: usize = 2_250;
const BMS_SAT_ROWS: usize = 1;
const BMS_SAT_OPS: usize = 80;
const BMS_RANDOM_OPS: usize = 250;
const MAX_ROW_PROBES: usize = 256;
const MAX_LIFT_STEP: f64 = 1e9;

#[derive(Debug, Clone, Copy)]
struct MoveEval {
    hard_score: f64,
    obj_tie: f64,
    achieves_feas: bool,
}

#[inline]
fn is_tabu(st: &LocalMipState, j: usize, delta: f64) -> bool {
    if delta > 0.0 {
        st.move_idx < st.allow_inc[j]
    } else {
        st.move_idx < st.allow_dec[j]
    }
}

#[inline]
fn propose_tight_val(
    model: &HalfRowModel,
    x_j: f64,
    gap_i: f64,
    a_ij: f64,
    j: usize,
) -> Option<f64> {
    if a_ij.abs() <= COEFF_EPS || model.is_fixed[j] {
        return None;
    }
    let raw = x_j - gap_i / a_ij;
    if !raw.is_finite() {
        return None;
    }
    let target = if model.is_int[j] {
        if a_ij > 0.0 { raw.floor() } else { raw.ceil() }
    } else {
        raw
    };
    let val = clamp_bounds(target, model.lb[j], model.ub[j]);
    if !val.is_finite() || val.abs() > MAX_VAR_MAG || (val - x_j).abs() <= COEFF_EPS {
        return None;
    }
    Some(val)
}

fn eval_move_score(
    model: &HalfRowModel,
    st: &mut LocalMipState,
    j: usize,
    new_val: f64,
) -> MoveEval {
    let delta = new_val - st.x[j];
    let s = model.col_starts[j];
    let e = model.col_starts[j + 1];
    let mut hard = 0.0_f64;
    let mut made = 0usize;
    let mut broke = 0usize;

    for pos in s..e {
        let row = model.col_rows[pos];
        let old_g = st.gap[row];
        let new_g = old_g + model.col_vals[pos] * delta;
        let was_sat = old_g <= HALF_ROW_TOL;
        let now_sat = new_g <= HALF_ROW_TOL;
        if !was_sat && now_sat {
            hard += st.w[row];
            made += 1;
        } else if was_sat && !now_sat {
            hard -= st.w[row];
            broke += 1;
        } else if !was_sat && !now_sat {
            if new_g < old_g - 1e-12 {
                let frac = ((old_g - new_g) / old_g.max(1e-9)).min(1.0);
                hard += 0.25 * st.w[row] * frac;
            } else if new_g > old_g + 1e-12 {
                let frac = ((new_g - old_g) / new_g.max(1e-9)).min(1.0);
                hard -= 0.25 * st.w[row] * frac;
            }
        }
    }

    let delta_obj = model.cost[j] * delta;
    if let Some(bound) = st.obj_bound {
        let old_ok = st.cur_obj <= bound;
        let new_ok = st.cur_obj + delta_obj <= bound;
        if !old_ok && new_ok {
            hard += st.w_obj;
        } else if old_ok && !new_ok {
            hard -= st.w_obj;
        } else if !old_ok && !new_ok && delta_obj < -1e-12 {
            let frac = ((-delta_obj) / (st.cur_obj - bound).max(1e-9)).min(1.0);
            hard += 0.1 * st.w_obj * frac;
        }
    }

    st.charge((e - s).max(1) as u64);
    MoveEval {
        hard_score: hard,
        obj_tie: -delta_obj / model.max_abs_cost,
        achieves_feas: broke == 0 && made >= st.unsat.len(),
    }
}

#[inline]
fn is_better_candidate(cand: (usize, MoveEval), cur: Option<(usize, f64, MoveEval)>) -> bool {
    let (j, ev) = cand;
    let Some((bj, _, bev)) = cur else {
        return true;
    };
    let tol = 1e-9 * ev.hard_score.abs().max(bev.hard_score.abs()).max(1.0);
    if ev.hard_score > bev.hard_score + tol {
        return true;
    }
    if (ev.hard_score - bev.hard_score).abs() <= tol {
        if ev.obj_tie > bev.obj_tie + 1e-9 {
            return true;
        }
        if (ev.obj_tie - bev.obj_tie).abs() <= 1e-9 {
            return j < bj;
        }
    }
    false
}

pub(super) fn lift_move(model: &HalfRowModel, st: &mut LocalMipState) -> bool {
    let n_obj = model.obj_vars.len();
    if n_obj == 0 {
        return false;
    }
    let samples = n_obj.min(BMS_OBJ_WINDOW);
    let mut best: Option<(usize, f64, f64)> = None;

    for idx in 0..samples {
        let col = if n_obj <= BMS_OBJ_WINDOW {
            model.obj_vars[idx]
        } else {
            model.obj_vars[st.rng.gen_range(n_obj)]
        };
        let cost = model.cost[col];
        let xj = st.x[col];
        let inc = cost < 0.0;
        let mut limit = if inc {
            (model.ub[col] - xj).min(MAX_LIFT_STEP)
        } else {
            (xj - model.lb[col]).min(MAX_LIFT_STEP)
        };
        if !limit.is_finite() || limit <= 1e-9 {
            continue;
        }
        let col_start = model.col_starts[col];
        let col_end = model.col_starts[col + 1];
        for pos in col_start..col_end {
            let coeff = model.col_vals[pos];
            let slack = (-st.gap[model.col_rows[pos]]).max(0.0);
            if inc && coeff > COEFF_EPS {
                limit = limit.min(slack / coeff);
            } else if !inc && coeff < -COEFF_EPS {
                limit = limit.min(slack / (-coeff));
            }
            if limit <= 1e-9 {
                break;
            }
        }
        st.charge((col_end - col_start).max(1) as u64);
        if model.is_int[col] {
            limit = limit.floor();
        }
        if limit <= 1e-9 {
            continue;
        }
        let delta = if inc { limit } else { -limit };
        let new_val = clamp_bounds(xj + delta, model.lb[col], model.ub[col]);
        if !new_val.is_finite() || new_val.abs() > MAX_VAR_MAG {
            continue;
        }
        let gain = -cost * (new_val - xj);
        if gain > 1e-9
            && best.is_none_or(|(bj, _, bg)| {
                gain > bg + 1e-9 || ((gain - bg).abs() <= 1e-9 && col < bj)
            })
        {
            best = Some((col, new_val, gain));
        }
    }

    if let Some((j, new_val, _)) = best {
        st.apply_move(model, j, new_val);
        return true;
    }
    false
}

fn propose_breakthrough_val(
    model: &HalfRowModel,
    j: usize,
    xj: f64,
    cur_obj: f64,
    target_obj: f64,
) -> Option<f64> {
    let c = model.cost[j];
    let inc = c < 0.0;
    let raw_step = if cur_obj > target_obj {
        (target_obj - cur_obj) / c
    } else if inc {
        1.0
    } else {
        -1.0
    };
    let candidate = if model.is_int[j] {
        let step = if inc {
            raw_step.ceil().max(1.0)
        } else {
            raw_step.floor().min(-1.0)
        };
        let target = clamp_bounds(xj + step, model.lb[j], model.ub[j]);
        if (target - xj).abs() > 1e-9 {
            target
        } else {
            let unit = if inc { xj + 1.0 } else { xj - 1.0 };
            clamp_bounds(unit, model.lb[j], model.ub[j])
        }
    } else {
        let step = if raw_step.is_finite() && raw_step.abs() > 1e-9 {
            raw_step.clamp(-MAX_LIFT_STEP, MAX_LIFT_STEP)
        } else if inc {
            1.0
        } else {
            -1.0
        };
        clamp_bounds(xj + step, model.lb[j], model.ub[j])
    };
    if !candidate.is_finite()
        || candidate.abs() > MAX_VAR_MAG
        || (candidate - xj).abs() <= COEFF_EPS
    {
        return None;
    }
    if -c * (candidate - xj) <= 1e-12 {
        return None;
    }
    Some(candidate)
}

pub(super) fn breakthrough_move(model: &HalfRowModel, st: &mut LocalMipState) -> bool {
    let n_obj = model.obj_vars.len();
    if n_obj == 0 {
        return false;
    }
    let target_obj = st
        .obj_bound
        .unwrap_or_else(|| strict_obj_target(st.cur_obj))
        .min(strict_obj_target(st.cur_obj));
    st.obj_bound = Some(target_obj);

    let samples = n_obj.min(BMS_OBJ_WINDOW);
    let mut best_nt: Option<(usize, f64, f64)> = None;
    let mut best_any: Option<(usize, f64, f64)> = None;

    for idx in 0..samples {
        let j = if n_obj <= BMS_OBJ_WINDOW {
            model.obj_vars[idx]
        } else {
            model.obj_vars[st.rng.gen_range(n_obj)]
        };
        let xj = st.x[j];
        let Some(new_val) = propose_breakthrough_val(model, j, xj, st.cur_obj, target_obj) else {
            continue;
        };
        let delta = new_val - xj;
        let s = model.col_starts[j];
        let e = model.col_starts[j + 1];
        let mut break_pen = 0.0_f64;
        for pos in s..e {
            let row = model.col_rows[pos];
            let new_g = st.gap[row] + model.col_vals[pos] * delta;
            if new_g > HALF_ROW_TOL {
                break_pen += st.w[row];
            }
        }
        st.charge((e - s).max(1) as u64);
        let gain = (-model.cost[j] * delta) / model.max_abs_cost;
        let score = gain / (1.0 + break_pen);
        let upd = |slot: &mut Option<(usize, f64, f64)>| {
            if slot.is_none_or(|(bj, _, bs)| {
                score > bs + 1e-12 || ((score - bs).abs() <= 1e-12 && j < bj)
            }) {
                *slot = Some((j, new_val, score));
            }
        };
        if !is_tabu(st, j, delta) {
            upd(&mut best_nt);
        }
        upd(&mut best_any);
    }

    if let Some((j, new_val, _)) = best_nt.or(best_any) {
        st.apply_move(model, j, new_val);
        return true;
    }
    st.bump_weights();
    false
}

fn scan_row_tight_moves(
    model: &HalfRowModel,
    st: &mut LocalMipState,
    row: usize,
    op_budget: &mut usize,
    allow_tabu: bool,
    best: &mut Option<(usize, f64, MoveEval)>,
) {
    let s = model.row_starts[row];
    let e = model.row_starts[row + 1];
    let rlen = e - s;
    if rlen == 0 || *op_budget == 0 {
        return;
    }
    let gap_i = st.gap[row];
    let probes = rlen.min(MAX_ROW_PROBES).min(*op_budget);
    for k in 0..probes {
        let pos = if rlen <= probes {
            s + k
        } else {
            s + st.rng.gen_range(rlen)
        };
        let j = model.row_cols[pos];
        let a = model.row_vals[pos];
        let Some(new_val) = propose_tight_val(model, st.x[j], gap_i, a, j) else {
            continue;
        };
        *op_budget = op_budget.saturating_sub(1);
        let delta = new_val - st.x[j];
        let tabu = is_tabu(st, j, delta);
        if tabu && !allow_tabu {
            let ev = eval_move_score(model, st, j, new_val);
            if ev.achieves_feas && is_better_candidate((j, ev), *best) {
                *best = Some((j, new_val, ev));
            }
        } else {
            let ev = eval_move_score(model, st, j, new_val);
            if is_better_candidate((j, ev), *best) {
                *best = Some((j, new_val, ev));
            }
        }
        if *op_budget == 0 {
            break;
        }
    }
}

fn try_unsat_tight_moves(model: &HalfRowModel, st: &mut LocalMipState) -> Option<(usize, f64)> {
    let n_unsat = st.unsat.len();
    let row_samples = n_unsat.min(BMS_UNSAT_ROWS);
    let mut ops = BMS_UNSAT_OPS;
    let mut best: Option<(usize, f64, MoveEval)> = None;

    for idx in 0..row_samples {
        if ops == 0 {
            break;
        }
        let row = if n_unsat <= BMS_UNSAT_ROWS {
            st.unsat[idx]
        } else {
            st.unsat[st.rng.gen_range(n_unsat)]
        };
        scan_row_tight_moves(model, st, row, &mut ops, false, &mut best);
    }

    let (j, val, ev) = best?;
    if ev.hard_score > 1e-9 || (ev.achieves_feas && ev.hard_score >= -1e-9) {
        Some((j, val))
    } else {
        None
    }
}

fn try_sat_tight_moves(model: &HalfRowModel, st: &mut LocalMipState) -> Option<(usize, f64)> {
    if model.num_rows <= st.unsat.len() {
        return None;
    }
    let mut ops = BMS_SAT_OPS;
    let mut best: Option<(usize, f64, MoveEval)> = None;
    let mut found_sat = 0usize;

    for _ in 0..8 {
        if found_sat >= BMS_SAT_ROWS || ops == 0 {
            break;
        }
        let row = st.rng.gen_range(model.num_rows);
        if st.gap[row] <= HALF_ROW_TOL {
            found_sat += 1;
            scan_row_tight_moves(model, st, row, &mut ops, false, &mut best);
        }
    }

    let (j, val, ev) = best?;
    if ev.hard_score > 1e-9 {
        Some((j, val))
    } else {
        None
    }
}

fn try_random_escape_move(model: &HalfRowModel, st: &mut LocalMipState) -> Option<(usize, f64)> {
    let n_unsat = st.unsat.len();
    if n_unsat == 0 {
        return None;
    }
    let mut ops = BMS_RANDOM_OPS;
    let mut best_nt: Option<(usize, f64, MoveEval)> = None;
    let mut best_any: Option<(usize, f64, MoveEval)> = None;
    let row_draws = n_unsat.min(6);

    for _ in 0..row_draws {
        if ops == 0 {
            break;
        }
        let row = st.unsat[st.rng.gen_range(n_unsat)];
        let s = model.row_starts[row];
        let e = model.row_starts[row + 1];
        let rlen = e - s;
        let probes = rlen.min(64).min(ops);
        let gap_i = st.gap[row];
        for k in 0..probes {
            let pos = if rlen <= probes {
                s + k
            } else {
                s + st.rng.gen_range(rlen)
            };
            let j = model.row_cols[pos];
            let a = model.row_vals[pos];
            let Some(new_val) = propose_tight_val(model, st.x[j], gap_i, a, j) else {
                continue;
            };
            ops = ops.saturating_sub(1);
            let ev = eval_move_score(model, st, j, new_val);
            if !is_tabu(st, j, new_val - st.x[j]) && is_better_candidate((j, ev), best_nt) {
                best_nt = Some((j, new_val, ev));
            }
            if is_better_candidate((j, ev), best_any) {
                best_any = Some((j, new_val, ev));
            }
            if ops == 0 {
                break;
            }
        }
    }

    best_nt.or(best_any).map(|(j, val, _)| (j, val))
}

pub(super) fn tight_move(model: &HalfRowModel, st: &mut LocalMipState) -> bool {
    if let Some((j, val)) = try_unsat_tight_moves(model, st) {
        st.apply_move(model, j, val);
        return true;
    }
    if let Some((j, val)) = try_sat_tight_moves(model, st) {
        st.apply_move(model, j, val);
        return true;
    }
    st.bump_weights();
    if let Some((j, val)) = try_random_escape_move(model, st) {
        st.apply_move(model, j, val);
        return true;
    }
    false
}
