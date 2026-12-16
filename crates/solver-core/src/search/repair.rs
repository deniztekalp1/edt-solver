//! Constraint-aware Elastic-LP mixed-integer feasibility repair.

#[path = "repair_sched.rs"]
mod sched;

pub(super) use sched::{
    RepairSchedule, prepare_crossover_bounds, run_node_repair_and_crossover,
    run_root_repair_and_crossover,
};

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::search::submip::{
    SubMipCaps, SubMipReq, build_compact_rins_submip, solve_compact_submip,
};
use crate::search::{BOUND_TOL, FEAS_TOL};
use crate::stats::LpTelemetry;
use crate::toggles::{Component, SolverToggles};

const REPAIR_MAX_VARS: usize = 60_000;
const REPAIR_MAX_NNZ: usize = 250_000;
const REPAIR_MIN_NBHD: usize = 24;
const REPAIR_MAX_NBHD: usize = 160;
const ELASTIC_MAX_DIM: usize = 8_000;
const ELASTIC_LP_ITER_CAP: u64 = 2_000;
const REPAIR_SUBMIP_NODES: u64 = 60;
const REPAIR_SUBMIP_LP_CAP: u64 = 3_000;

/// Read-only context for [`try_elastic_feasibility_repair`].
#[derive(Clone, Copy)]
pub(super) struct ElasticRepairCtx<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) cur_lb: &'a [f64],
    pub(super) cur_ub: &'a [f64],
    pub(super) lp_primal: &'a [f64],
    pub(super) lp_reduced_costs: Option<&'a [f64]>,
    pub(super) down_locks: &'a [u32],
    pub(super) up_locks: &'a [u32],
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) toggles: &'a SolverToggles,
    pub(super) allow_submip: bool,
}

#[inline]
fn clamp_finite(val: f64, lb: f64, ub: f64) -> f64 {
    let v = if val.is_finite() { val } else { 0.0 };
    if lb <= ub { v.max(lb).min(ub) } else { lb }
}

#[inline]
fn det_hash(seed: u64, col: usize) -> u64 {
    let mut z = seed
        .wrapping_add((col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB)
}

#[inline]
fn is_int(vt: VarType) -> bool {
    matches!(vt, VarType::Binary | VarType::Integer)
}

struct RowViol {
    violated: Vec<(usize, f64)>,
    tight: Vec<bool>,
    total: f64,
}

fn eval_row_violations(reduced: &MipProblem, x: &[f64]) -> Option<RowViol> {
    let (mut violated, mut tight, mut total) = (Vec::new(), vec![false; reduced.num_rows()], 0.0);
    for (r, row) in reduced.rows.iter().enumerate() {
        if row.sense == RowSense::Free {
            continue;
        }
        let mut act = 0.0_f64;
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let term = a * x[col.as_usize()];
            if !a.is_finite() || !term.is_finite() {
                return None;
            }
            act += term;
        }
        if !act.is_finite() {
            return None;
        }
        let lv = if row.lhs.is_finite() {
            (row.lhs - act).max(0.0)
        } else {
            0.0
        };
        let hv = if row.rhs.is_finite() {
            (act - row.rhs).max(0.0)
        } else {
            0.0
        };
        let v = lv.max(hv);
        if v > FEAS_TOL {
            violated.push((r, v));
            total += v;
            tight[r] = true;
        } else if (row.lhs.is_finite() && (act - row.lhs).abs() <= 1e-4)
            || (row.rhs.is_finite() && (row.rhs - act).abs() <= 1e-4)
        {
            tight[r] = true;
        }
    }
    total.is_finite().then_some(RowViol {
        violated,
        tight,
        total,
    })
}

fn build_seeds(ctx: &ElasticRepairCtx<'_>) -> Vec<Vec<f64>> {
    let n = ctx.reduced.num_vars();
    let sign = if ctx.orig_problem.obj_sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let (mut s0, mut s1, mut diff) = (Vec::with_capacity(n), Vec::with_capacity(n), false);
    for j in 0..n {
        let (x, lb, ub) = (ctx.lp_primal[j], ctx.cur_lb[j], ctx.cur_ub[j]);
        if !is_int(ctx.reduced.vars[j].var_type) {
            let vc = clamp_finite(x, lb, ub);
            s0.push(vc);
            s1.push(vc);
            continue;
        }
        let v0 = clamp_finite(x.round(), lb, ub);
        let lr = if (x - x.round()).abs() <= 1e-6 {
            x.round()
        } else if ctx.up_locks[j] < ctx.down_locks[j] {
            x.ceil()
        } else if ctx.down_locks[j] < ctx.up_locks[j] || sign * ctx.reduced.vars[j].obj >= 0.0 {
            x.floor()
        } else {
            x.ceil()
        };
        let v1 = clamp_finite(lr, lb, ub);
        diff |= (v0 - v1).abs() > 0.5;
        s0.push(v0);
        s1.push(v1);
    }
    if diff { vec![s0, s1] } else { vec![s0] }
}

fn verify_or_polish_cont(
    ctx: &ElasticRepairCtx<'_>,
    cand: &[f64],
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    let mut clean = cand.to_vec();
    polish_reduced_solution(ctx.reduced, &mut clean);
    let orig = ctx.map.unmap_solution(&clean);
    if let Some(obj) = verify_original_solution(ctx.orig_problem, &orig) {
        return Some((obj, orig));
    }
    let has_cont = ctx.reduced.vars.iter().any(|v| !is_int(v.var_type));
    if !has_cont || ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let (mut lb, mut ub) = (ctx.cur_lb.to_vec(), ctx.cur_ub.to_vec());
    for (j, v) in ctx.reduced.vars.iter().enumerate() {
        if is_int(v.var_type) {
            (lb[j], ub[j]) = (clean[j], clean[j]);
        }
    }
    let compact =
        build_compact_rins_submip(ctx.reduced, &lb, &ub, ELASTIC_MAX_DIM, ELASTIC_MAX_DIM)?;
    let max_iters = ctx.budget.remaining_lp_iters(*lp_iters, 1_000) as u64;
    if max_iters == 0 {
        return None;
    }
    let lp = LpProblem::from_mip(&compact.mip, None, None);
    let mut solver = DualSimplexSolver::new(&lp, true);
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(0.20),
        seed: ctx.seed,
        ..LpConfig::default()
    };
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
    *lp_iters += sol.iters;
    lp_tel.merge(&solver.take_telemetry());
    if sol.status != LpStatus::Optimal {
        return None;
    }
    let mut full = compact.expand(&sol.primal);
    polish_reduced_solution(ctx.reduced, &mut full);
    let rep = ctx.map.unmap_solution(&full);
    verify_original_solution(ctx.orig_problem, &rep).map(|obj| (obj, rep))
}

fn extract_neighborhood(ctx: &ElasticRepairCtx<'_>, rv: &RowViol, max_free: usize) -> Vec<bool> {
    let n = ctx.reduced.num_vars();
    let free: Vec<bool> = (0..n)
        .map(|j| {
            is_int(ctx.reduced.vars[j].var_type) && (ctx.cur_ub[j] - ctx.cur_lb[j]) > BOUND_TOL
        })
        .collect();
    let (mut hop1, mut vpot, mut vdeg) = (vec![false; n], vec![0.0_f64; n], vec![0u32; n]);
    for &(r, viol) in &rv.violated {
        for (&col, &a) in ctx.reduced.rows[r]
            .cols
            .iter()
            .zip(ctx.reduced.rows[r].vals.iter())
        {
            let c = col.as_usize();
            if free[c] && a.abs() > 1e-12 {
                hop1[c] = true;
                vpot[c] += viol * a.abs().clamp(1e-3, 1e3);
                vdeg[c] = vdeg[c].saturating_add(1);
            }
        }
    }
    let hop1_cnt = hop1.iter().filter(|&&b| b).count();
    let mut cscore = vec![0.0_f64; n];
    if hop1_cnt < max_free {
        for (r, row) in ctx.reduced.rows.iter().enumerate() {
            if !row.cols.iter().any(|c| hop1[c.as_usize()]) {
                continue;
            }
            let w = if rv.tight[r] { 4.0 } else { 1.5 };
            for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
                let c = col.as_usize();
                if free[c] && !hop1[c] && a.abs() > 1e-12 {
                    cscore[c] = (cscore[c] + w).min(32.0);
                }
            }
        }
    }
    let mut cands: Vec<usize> = (0..n).filter(|&j| hop1[j] || cscore[j] > 0.0).collect();
    if cands.len() < REPAIR_MIN_NBHD {
        cands.extend((0..n).filter(|&j| free[j] && !hop1[j] && cscore[j] == 0.0));
    }
    let max_obj = cands.iter().fold(1.0_f64, |m, &j| {
        let o = ctx.reduced.vars[j].obj.abs();
        if o.is_finite() { m.max(o) } else { m }
    });
    let max_rc = ctx.lp_reduced_costs.map_or(0.0, |rcs| {
        cands.iter().fold(0.0_f64, |m, &j| {
            if j < rcs.len() && rcs[j].is_finite() {
                m.max(rcs[j].abs())
            } else {
                m
            }
        })
    });
    let mut scored: Vec<(usize, f64, u64)> = cands
        .into_iter()
        .map(|j| {
            let base = if hop1[j] {
                100.0 + (1.0 + vpot[j]).ln() * 8.0 + f64::from(vdeg[j].min(16))
            } else {
                cscore[j]
            };
            let rc_b = ctx.lp_reduced_costs.map_or(0.0, |rcs| {
                if max_rc > 1e-9 && j < rcs.len() && rcs[j].is_finite() {
                    3.0 / (1.0 + 4.0 * (rcs[j].abs() / max_rc).clamp(0.0, 1.0))
                } else {
                    0.0
                }
            });
            let h = det_hash(ctx.seed, j);
            let ob = 1.5 / (1.0 + ctx.reduced.vars[j].obj.abs() / max_obj);
            (j, base + rc_b + ob + 0.05 * ((h & 1023) as f64 / 1024.0), h)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let target = hop1_cnt
        .max(REPAIR_MIN_NBHD)
        .max(hop1_cnt.saturating_mul(2).min(64))
        .min(max_free);
    let mut in_nbhd = vec![false; n];
    for &(j, _, _) in scored.iter().take(target) {
        in_nbhd[j] = true;
    }
    in_nbhd
}

struct ElasticLpData {
    mip: MipProblem,
    sub_to_red: Vec<usize>,
}

fn push_slack(
    vars: &mut Vec<Variable>,
    cols: &mut Vec<ColIdx>,
    vals: &mut Vec<f64>,
    w: f64,
    c: f64,
) -> Option<()> {
    let idx = vars.len();
    if idx >= ELASTIC_MAX_DIM {
        return None;
    }
    vars.push(Variable {
        name: format!("_es{idx}"),
        var_type: VarType::Continuous,
        lb: 0.0,
        ub: f64::INFINITY,
        obj: w,
    });
    cols.push(ColIdx(idx as u32));
    vals.push(c);
    Some(())
}

fn build_elastic_vars(
    ctx: &ElasticRepairCtx<'_>,
    in_nbhd: &[bool],
) -> Option<(Vec<usize>, Vec<usize>, Vec<Variable>)> {
    let n = ctx.reduced.num_vars();
    let (mut red_to_sub, mut sub_to_red, mut max_obj) = (vec![usize::MAX; n], Vec::new(), 1.0_f64);
    for j in 0..n {
        let free = if is_int(ctx.reduced.vars[j].var_type) {
            in_nbhd[j]
        } else {
            (ctx.cur_ub[j] - ctx.cur_lb[j]) > BOUND_TOL
        };
        if !free {
            continue;
        }
        if ctx.reduced.vars[j].obj.is_finite() {
            max_obj = max_obj.max(ctx.reduced.vars[j].obj.abs());
        }
        red_to_sub[j] = sub_to_red.len();
        sub_to_red.push(j);
        if sub_to_red.len() > ELASTIC_MAX_DIM {
            return None;
        }
    }
    if sub_to_red.is_empty() {
        return None;
    }
    let eps = 1e-4 / (1.0 + max_obj);
    let sign = if ctx.orig_problem.obj_sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let vars = sub_to_red
        .iter()
        .map(|&j| Variable {
            name: ctx.reduced.vars[j].name.clone(),
            var_type: VarType::Continuous,
            lb: ctx.cur_lb[j],
            ub: ctx.cur_ub[j],
            obj: if ctx.reduced.vars[j].obj.is_finite() {
                eps * sign * ctx.reduced.vars[j].obj
            } else {
                0.0
            },
        })
        .collect();
    Some((red_to_sub, sub_to_red, vars))
}

fn build_elastic_sub_lp(
    ctx: &ElasticRepairCtx<'_>,
    x_cand: &[f64],
    in_nbhd: &[bool],
    rv: &RowViol,
) -> Option<ElasticLpData> {
    let (red_to_sub, sub_to_red, mut vars) = build_elastic_vars(ctx, in_nbhd)?;
    let mut is_viol = vec![false; ctx.reduced.num_rows()];
    for &(r, _) in &rv.violated {
        is_viol[r] = true;
    }
    let mut rows = Vec::new();
    for (r, row) in ctx.reduced.rows.iter().enumerate() {
        if row.sense == RowSense::Free {
            continue;
        }
        let (mut fixed_act, mut cols, mut vals) = (0.0_f64, Vec::new(), Vec::new());
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            if !a.is_finite() {
                return None;
            }
            let c = col.as_usize();
            if red_to_sub[c] == usize::MAX {
                fixed_act += a * x_cand[c];
            } else if a.abs() > 1e-12 {
                cols.push(ColIdx(red_to_sub[c] as u32));
                vals.push(a);
            }
        }
        if !fixed_act.is_finite() || cols.is_empty() {
            continue;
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
        let w = if is_viol[r] {
            10.0
        } else if rv.tight[r] {
            2.0
        } else {
            1.0
        };
        if lhs.is_finite() {
            push_slack(&mut vars, &mut cols, &mut vals, w, 1.0)?;
        }
        if rhs.is_finite() {
            push_slack(&mut vars, &mut cols, &mut vals, w, -1.0)?;
        }
        if rows.len() >= ELASTIC_MAX_DIM {
            return None;
        }
        rows.push(ConstraintRow {
            name: row.name.clone(),
            sense: row.sense,
            lhs,
            rhs,
            cols,
            vals,
        });
    }
    (!rows.is_empty()).then(|| ElasticLpData {
        mip: MipProblem::new(
            "_elastic".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        ),
        sub_to_red,
    })
}

enum PhaseA {
    Feasible(f64, Vec<f64>),
    Improved(Vec<f64>),
    None,
}

fn run_elastic_lp_phase(
    ctx: &ElasticRepairCtx<'_>,
    x_cand: &[f64],
    in_nbhd: &[bool],
    rv: &RowViol,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> PhaseA {
    let max_iters = ctx
        .budget
        .remaining_lp_iters(*lp_iters, ELASTIC_LP_ITER_CAP as usize) as u64;
    if max_iters == 0 || ctx.budget.is_time_exceeded() {
        return PhaseA::None;
    }
    let Some(el) = build_elastic_sub_lp(ctx, x_cand, in_nbhd, rv) else {
        return PhaseA::None;
    };
    let lp = LpProblem::from_mip(&el.mip, None, None);
    let mut solver = DualSimplexSolver::new(&lp, true);
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(0.25),
        seed: ctx.seed,
        ..LpConfig::default()
    };
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
    *lp_iters += sol.iters;
    lp_tel.merge(&solver.take_telemetry());
    if !matches!(sol.status, LpStatus::Optimal | LpStatus::IterationLimit)
        || sol.primal.len() < el.sub_to_red.len()
    {
        return PhaseA::None;
    }
    let mut best: Option<(Vec<f64>, f64)> = None;
    for mode in 0..2u8 {
        let mut x_try = x_cand.to_vec();
        for (sc, &j) in el.sub_to_red.iter().enumerate() {
            let v = sol.primal[sc];
            let next = if !is_int(ctx.reduced.vars[j].var_type) {
                v
            } else if mode == 0 || (v - v.round()).abs() <= 1e-6 {
                v.round()
            } else if ctx.up_locks[j] < ctx.down_locks[j] {
                v.ceil()
            } else {
                v.floor()
            };
            x_try[j] = clamp_finite(next, ctx.cur_lb[j], ctx.cur_ub[j]);
        }
        if let Some((obj, orig)) = verify_or_polish_cont(ctx, &x_try, lp_iters, lp_tel) {
            return PhaseA::Feasible(obj, orig);
        }
        if let Some(s) = eval_row_violations(ctx.reduced, &x_try)
            && s.total < rv.total - 1e-6
            && best.as_ref().is_none_or(|b| s.total < b.1)
        {
            best = Some((x_try, s.total));
        }
    }
    best.map_or(PhaseA::None, |(v, _)| PhaseA::Improved(v))
}

fn run_submip_repair_phase(
    ctx: &ElasticRepairCtx<'_>,
    x_best: &[f64],
    in_nbhd: &[bool],
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    if !ctx.allow_submip
        || ctx.budget.remaining_secs() <= 0.03
        || ctx.budget.lp_iters_exceeded(*lp_iters)
    {
        return None;
    }
    let (mut sub_lb, mut sub_ub, mut free_ints) =
        (ctx.cur_lb.to_vec(), ctx.cur_ub.to_vec(), 0usize);
    for j in 0..ctx.reduced.num_vars() {
        if !is_int(ctx.reduced.vars[j].var_type) {
            continue;
        }
        if in_nbhd[j] {
            free_ints += usize::from((ctx.cur_ub[j] - ctx.cur_lb[j]) > BOUND_TOL);
        } else {
            (sub_lb[j], sub_ub[j]) = (x_best[j], x_best[j]);
        }
    }
    if free_ints == 0 {
        return None;
    }
    let compact = build_compact_rins_submip(ctx.reduced, &sub_lb, &sub_ub, 10_000, 14_000)
        .or_else(|| {
            sched::unfix_infeasible_rows(
                ctx.reduced,
                ctx.cur_lb,
                ctx.cur_ub,
                &mut sub_lb,
                &mut sub_ub,
                &mut free_ints,
                REPAIR_MAX_NBHD,
            );
            build_compact_rins_submip(ctx.reduced, &sub_lb, &sub_ub, 10_000, 14_000)
        })?;
    let req = SubMipReq {
        orig_problem: ctx.orig_problem,
        reduced: ctx.reduced,
        map: ctx.map,
        cur_lb: ctx.cur_lb,
        cur_ub: ctx.cur_ub,
        lp_primal: ctx.lp_primal,
        lp_reduced_costs: ctx.lp_reduced_costs,
        max_nodes: REPAIR_SUBMIP_NODES,
        budget: ctx.budget,
        seed: ctx.seed.wrapping_add(0x517C),
        toggles: ctx.toggles,
    };
    let caps = SubMipCaps {
        max_vars: 10_000,
        max_rows: 14_000,
        local_lp_iter_cap: Some(REPAIR_SUBMIP_LP_CAP),
        skip_presolve: compact.mip.num_vars() > 3_000,
    };
    solve_compact_submip(&req, &compact, caps, lp_iters, lp_tel)
}

/// Constraint-aware two-phase (Elastic LP + bounded Sub-MIP) mixed-integer feasibility repair.
pub(super) fn try_elastic_feasibility_repair(
    ctx: &ElasticRepairCtx<'_>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    let n = ctx.reduced.num_vars();
    if !ctx.toggles.is_enabled(Component::Repair)
        || n == 0
        || n > REPAIR_MAX_VARS
        || ctx.reduced.num_nnz() > REPAIR_MAX_NNZ
        || ctx.budget.remaining_secs() <= 0.02
        || ctx.budget.lp_iters_exceeded(*lp_iters)
        || !ctx.reduced.vars.iter().any(|v| is_int(v.var_type))
    {
        return None;
    }
    let mut best_seed: Option<(Vec<f64>, RowViol)> = None;
    for cand in build_seeds(ctx) {
        let Some(rv) = eval_row_violations(ctx.reduced, &cand) else {
            continue;
        };
        if rv.violated.is_empty() {
            if let Some(res) = verify_or_polish_cont(ctx, &cand, lp_iters, lp_tel) {
                return Some(res);
            }
            continue;
        }
        if best_seed.as_ref().is_none_or(|b| rv.total < b.1.total) {
            best_seed = Some((cand, rv));
        }
    }
    let (mut x_best, mut rv) = best_seed?;
    let mut in_nbhd = extract_neighborhood(ctx, &rv, REPAIR_MAX_NBHD);
    if !in_nbhd.iter().any(|&b| b) {
        return None;
    }
    match run_elastic_lp_phase(ctx, &x_best, &in_nbhd, &rv, lp_iters, lp_tel) {
        PhaseA::Feasible(obj, sol) => return Some((obj, sol)),
        PhaseA::Improved(next_x) => {
            if let Some(nr) = eval_row_violations(ctx.reduced, &next_x)
                && !nr.violated.is_empty()
            {
                (x_best, rv) = (next_x, nr);
                in_nbhd = extract_neighborhood(ctx, &rv, REPAIR_MAX_NBHD);
            }
        }
        PhaseA::None => {}
    }
    run_submip_repair_phase(ctx, &x_best, &in_nbhd, lp_iters, lp_tel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::heuristics::ElitePool;
    use crate::search::submip::try_elite_crossover_submip;

    fn make_coupled_equality_mip() -> MipProblem {
        // 6 binaries x0..x5 + 1 continuous y in [0, 10]:
        //   x0 + x1 = 1,  x2 + x3 = 1,  x0 + x2 = 1,  x4 + x5 = 1,  x1 + x4 = 1,
        //   y - 3*x0 - 2*x5 >= 0.
        // Feasible binary assignments: (1,0,0,1,1,0) with y>=3 and (0,1,1,0,0,1) with y>=2.
        // Nearest rounding of LP point (0.6,0.4,0.6,0.4,0.6,0.4,0.0) is (1,0,1,0,1,0,0),
        // which is infeasible AND has ZERO feasible single-variable flips!
        let mut vars: Vec<Variable> = (0..6)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        vars.push(Variable {
            name: "y".into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 10.0,
            obj: 1.0,
        });
        let eq = |name: &str, a: u32, b: u32| ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: vec![ColIdx(a), ColIdx(b)],
            vals: vec![1.0, 1.0],
        };
        let rows = vec![
            eq("e01", 0, 1),
            eq("e23", 2, 3),
            eq("e02", 0, 2),
            eq("e45", 4, 5),
            eq("e14", 1, 4),
            ConstraintRow {
                name: "link_y".into(),
                sense: RowSense::Ge,
                lhs: 0.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(6), ColIdx(0), ColIdx(5)],
                vals: vec![1.0, -3.0, -2.0],
            },
        ];
        MipProblem::new(
            "coupled_eq".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn elastic_repair_solves_coupled_equality_where_1flip_fails_deterministically() {
        let prob = make_coupled_equality_mip();
        let map = PresolveMap {
            orig_num_vars: 7,
            reduced_to_orig: (0..7).collect(),
            fixed_values: vec![None; 7],
            postsolve_ops: Vec::new(),
        };
        // Confirm naive rounding AND every single-binary flip from it are infeasible!
        let rounded = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        assert!(verify_original_solution(&prob, &rounded).is_none());
        for flip in 0..6 {
            let mut one_flip = rounded.clone();
            one_flip[flip] = 1.0 - one_flip[flip];
            one_flip[6] = 5.0;
            assert!(
                verify_original_solution(&prob, &one_flip).is_none(),
                "1-flip on x{flip} must remain infeasible"
            );
        }

        let cur_lb = vec![0.0; 7];
        let cur_ub = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0];
        let lp_primal = vec![0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.0];
        let locks = vec![2u32; 7];
        let toggles = SolverToggles::default();
        let cap = 800u64;
        let ctx = ElasticRepairCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &cur_lb,
            cur_ub: &cur_ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            down_locks: &locks,
            up_locks: &locks,
            budget: Budget::deterministic(Some(60), Some(cap)),
            seed: 42,
            toggles: &toggles,
            allow_submip: true,
        };
        let (mut iters_a, mut tel_a) = (0u64, LpTelemetry::default());
        let res_a = try_elastic_feasibility_repair(&ctx, &mut iters_a, &mut tel_a);
        let (mut iters_b, mut tel_b) = (0u64, LpTelemetry::default());
        let res_b = try_elastic_feasibility_repair(&ctx, &mut iters_b, &mut tel_b);

        assert_eq!(res_a, res_b, "elastic repair must be bit-identical");
        assert_eq!(iters_a, iters_b);
        assert!(iters_a <= cap, "LP iter budget exceeded: {iters_a} > {cap}");
        assert!(
            res_a.is_some(),
            "must repair coupled-equality infeasibility"
        );
        if let Some((obj, sol)) = res_a {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }
    }

    fn make_crossover_test_mip() -> MipProblem {
        // Block A: x0 + x1 = 1 (costs 10, 1). Block B: x2 + x3 = 1 (costs 10, 1).
        // Agreeing binaries x4..x9 with x4+..+x9 <= 3 (cost 5).
        let costs = [10.0, 1.0, 10.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(j, &obj)| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "blk_a".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "blk_b".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "extra".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: (4..10).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 6],
            },
        ];
        MipProblem::new(
            "xover".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn elite_pool_deduplicates_and_crossover_recombines_suboptimal_incumbents() {
        let prob = make_crossover_test_mip();
        let x_infeas = vec![0.0; 10];
        let x1 = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // obj = 11
        let x2 = vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // obj = 11
        let x3 = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // obj = 25
        let x4 = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]; // obj = 25
        let x5 = vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; // obj = 25

        let mut pool = ElitePool::default();
        assert!(
            !pool.try_insert(&prob, &x_infeas),
            "infeasible must be rejected"
        );
        assert!(pool.try_insert(&prob, &x1));
        assert!(!pool.try_insert(&prob, &x1), "duplicate must be rejected");
        assert!(pool.try_insert(&prob, &x2));
        assert_eq!(pool.len(), 2);

        let pair = pool.select_crossover_pair(&prob, 0);
        assert!(pair.is_some());
        if let Some((p1, p2, best_min)) = pair {
            assert!((best_min - 11.0).abs() <= 1e-6);
            let map = PresolveMap {
                orig_num_vars: 10,
                reduced_to_orig: (0..10).collect(),
                fixed_values: vec![None; 10],
                postsolve_ops: Vec::new(),
            };
            let (lb, ub, lp_primal) = (vec![0.0; 10], vec![1.0; 10], vec![0.5; 10]);
            let toggles = SolverToggles::default();
            let cap = 600u64;
            let req = SubMipReq {
                orig_problem: &prob,
                reduced: &prob,
                map: &map,
                cur_lb: &lb,
                cur_ub: &ub,
                lp_primal: &lp_primal,
                lp_reduced_costs: None,
                max_nodes: 40,
                budget: Budget::deterministic(Some(40), Some(cap)),
                seed: 42,
                toggles: &toggles,
            };
            let (mut it_a, mut tel_a) = (0u64, LpTelemetry::default());
            let res_a = try_elite_crossover_submip(&req, (p1, p2, best_min), &mut it_a, &mut tel_a);
            let (mut it_b, mut tel_b) = (0u64, LpTelemetry::default());
            let res_b = try_elite_crossover_submip(&req, (p1, p2, best_min), &mut it_b, &mut tel_b);
            assert_eq!(res_a, res_b, "elite crossover must be deterministic");
            assert_eq!(it_a, it_b);
            assert!(it_a <= cap, "LP iter budget exceeded: {it_a} > {cap}");
            assert!(
                res_a.is_some(),
                "crossover must combine x1 and x2 to beat 11.0"
            );
            if let Some((obj, sol)) = res_a {
                assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
                assert!((obj - 2.0).abs() <= 1e-6, "expected optimum 2.0, got {obj}");
            }
        }

        // Pool capacity cap = 4.
        assert!(pool.try_insert(&prob, &x3));
        assert!(pool.try_insert(&prob, &x4));
        assert_eq!(pool.len(), 4);
        let _ = pool.try_insert(&prob, &x5);
        assert_eq!(pool.len(), 4, "pool capacity must never exceed 4");
    }

    #[test]
    fn elastic_repair_enforces_strict_lp_iter_caps_without_overshoot() {
        let prob = make_coupled_equality_mip();
        let map = PresolveMap {
            orig_num_vars: 7,
            reduced_to_orig: (0..7).collect(),
            fixed_values: vec![None; 7],
            postsolve_ops: Vec::new(),
        };
        let cur_lb = vec![0.0; 7];
        let cur_ub = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0];
        let lp_primal = vec![0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.0];
        let locks = vec![2u32; 7];
        let toggles = SolverToggles::default();

        for cap in [0u64, 1, 5, 20, 100] {
            let ctx = ElasticRepairCtx {
                orig_problem: &prob,
                reduced: &prob,
                map: &map,
                cur_lb: &cur_lb,
                cur_ub: &cur_ub,
                lp_primal: &lp_primal,
                lp_reduced_costs: None,
                down_locks: &locks,
                up_locks: &locks,
                budget: Budget::deterministic(Some(40), Some(cap)),
                seed: 123,
                toggles: &toggles,
                allow_submip: true,
            };
            let (mut it1, mut tel1) = (0u64, LpTelemetry::default());
            let r1 = try_elastic_feasibility_repair(&ctx, &mut it1, &mut tel1);
            let (mut it2, mut tel2) = (0u64, LpTelemetry::default());
            let r2 = try_elastic_feasibility_repair(&ctx, &mut it2, &mut tel2);
            assert_eq!(r1, r2, "must be deterministic at cap={cap}");
            assert_eq!(it1, it2);
            assert!(it1 <= cap, "LP iter cap overshot: {it1} > {cap}");
            if let Some((obj, sol)) = r1 {
                assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            }
        }
    }
}
