//! Deterministic Objective Feasibility Pump (Fischetti-Glover-Lodi / Bertacco-Fischetti-Lodi)
//! operating via warm-started `DualSimplexSolver::solve_with_bounds_and_obj`.

use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpSolution, LpStatus};
use crate::problem::VarType;
use crate::search::heuristics::{HeurCtx, polish_reduced_solution, verify_original_solution};

const INT_TOL: f64 = 1e-6;

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn round_and_hash_integers(
    cur_x: &[f64],
    cur_lb: &[f64],
    cur_ub: &[f64],
    int_cols: &[usize],
    x_tilde: &mut [f64],
) -> (f64, f64, u64) {
    let (mut max_frac, mut l1_dist, mut hash) = (0.0_f64, 0.0_f64, 0xcbf2_9ce4_8422_2325_u64);
    for &j in int_cols {
        let v = cur_x[j];
        let r = v.round().clamp(cur_lb[j], cur_ub[j]);
        x_tilde[j] = r;
        let diff = (v - r).abs();
        max_frac = max_frac.max(diff);
        l1_dist += diff;
        hash = (hash ^ (r as i64) as u64).wrapping_mul(0x0100_0000_01b3);
    }
    (max_frac, l1_dist, hash)
}

fn flip_int_var(j: usize, cur_val: f64, lb: f64, ub: f64, x_tilde: &mut [f64]) {
    let cur_t = x_tilde[j];
    let dir = if cur_t <= cur_val { 1.0 } else { -1.0 };
    let primary = (cur_t + dir).clamp(lb, ub);
    let target = if (primary - cur_t).abs() > 0.5 {
        primary
    } else {
        (cur_t - dir).clamp(lb, ub)
    };
    if (target - cur_t).abs() > 0.5 {
        x_tilde[j] = target;
    }
}

fn perturb_rounded_vector(
    ctx: &HeurCtx<'_>,
    cur_x: &[f64],
    int_cols: &[usize],
    strong_restart: bool,
    rng: &mut u64,
    x_tilde: &mut [f64],
) {
    if strong_restart {
        let mut flipped = 0usize;
        for &j in int_cols {
            let frac = (cur_x[j] - x_tilde[j]).abs();
            if ((xorshift64(rng) % 1000) as f64 / 1000.0) < frac + 0.15 {
                flip_int_var(j, cur_x[j], ctx.cur_lb[j], ctx.cur_ub[j], x_tilde);
                flipped += 1;
                if flipped >= int_cols.len().min(32) {
                    return;
                }
            }
        }
        if flipped > 0 {
            return;
        }
    }
    let mut ranked: Vec<(usize, f64)> = int_cols
        .iter()
        .map(|&j| (j, (cur_x[j] - x_tilde[j]).abs()))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let flip_count = (5 + (xorshift64(rng) as usize) % 10).min(ranked.len());
    for &(j, _) in ranked.iter().take(flip_count) {
        flip_int_var(j, cur_x[j], ctx.cur_lb[j], ctx.cur_ub[j], x_tilde);
    }
}

struct PumpWork {
    pump_lb: Vec<f64>,
    pump_ub: Vec<f64>,
    fp_obj: Vec<f64>,
    obj_norm: Vec<f64>,
}

impl PumpWork {
    fn new(ctx: &HeurCtx<'_>) -> Self {
        let scale = ctx.lp.obj.iter().fold(1.0_f64, |acc, &c| acc.max(c.abs()));
        Self {
            pump_lb: ctx.cur_lb.to_vec(),
            pump_ub: ctx.cur_ub.to_vec(),
            fp_obj: vec![0.0_f64; ctx.lp.num_cols],
            obj_norm: ctx.lp.obj.iter().map(|&c| c / scale).collect(),
        }
    }

    fn prepare_step(
        &mut self,
        ctx: &HeurCtx<'_>,
        cur_x: &[f64],
        x_tilde: &[f64],
        int_cols: &[usize],
        alpha: f64,
    ) {
        self.pump_lb.copy_from_slice(ctx.cur_lb);
        self.pump_ub.copy_from_slice(ctx.cur_ub);
        for (dst, &c) in self.fp_obj.iter_mut().zip(self.obj_norm.iter()) {
            *dst = alpha * c;
        }
        for &j in int_cols {
            let (xt, lb, ub) = (x_tilde[j], ctx.cur_lb[j], ctx.cur_ub[j]);
            if xt <= lb + 1e-9 {
                self.fp_obj[j] += 1.0;
            } else if xt >= ub - 1e-9 {
                self.fp_obj[j] -= 1.0;
            } else {
                // Interior general integer: `cur_x[j]` stays strictly inside the tightened
                // half-space whether perturbed or not, giving exact directional L1 pull toward `xt`.
                let diff = cur_x[j] - xt;
                if diff > INT_TOL {
                    self.pump_lb[j] = xt;
                    self.fp_obj[j] += 1.0;
                } else if diff < -INT_TOL {
                    self.pump_ub[j] = xt;
                    self.fp_obj[j] -= 1.0;
                }
            }
        }
    }
}

fn verify_pump_candidate(ctx: &HeurCtx<'_>, candidate: &[f64]) -> Option<(f64, Vec<f64>)> {
    let mut polished = candidate.to_vec();
    polish_reduced_solution(ctx.reduced, &mut polished);
    let orig_sol = ctx.map.unmap_solution(&polished);
    verify_original_solution(ctx.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
}

fn solve_pump_lp(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    work: &PumpWork,
    cur_basis: &Basis,
    pump_iter: usize,
    lp_iters_used: &mut u64,
) -> Option<LpSolution> {
    let step_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 1_000) as u64;
    if step_iters == 0 {
        return None;
    }
    let lp_cfg = LpConfig {
        max_iters: step_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed.wrapping_add(pump_iter as u64 + 1),
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let mut sol = lp_solver.solve_with_bounds_and_obj(
        &work.pump_lb,
        &work.pump_ub,
        Some(&work.fp_obj),
        Some(cur_basis),
        &lp_cfg,
    );
    *lp_iters_used += sol.iters;
    if matches!(sol.status, LpStatus::NumericalError | LpStatus::Infeasible)
        && !ctx.budget.is_time_exceeded()
    {
        let retry_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 1_000) as u64;
        if retry_iters > 0 {
            let cfg = LpConfig {
                max_iters: retry_iters,
                use_scaling: true,
                ..lp_cfg
            };
            sol = lp_solver.solve_with_bounds_and_obj(
                ctx.cur_lb,
                ctx.cur_ub,
                Some(&work.fp_obj),
                None,
                &cfg,
            );
            *lp_iters_used += sol.iters;
        }
    }
    (sol.status == LpStatus::Optimal).then_some(sol)
}

fn try_fixed_int_lp_repair(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    work: &mut PumpWork,
    x_tilde: &[f64],
    int_cols: &[usize],
    cur_basis: &Basis,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let step_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 350) as u64;
    if step_iters == 0 || ctx.budget.is_time_exceeded() {
        return None;
    }
    work.pump_lb.copy_from_slice(ctx.cur_lb);
    work.pump_ub.copy_from_slice(ctx.cur_ub);
    for &j in int_cols {
        work.pump_lb[j] = x_tilde[j];
        work.pump_ub[j] = x_tilde[j];
    }
    let lp_cfg = LpConfig {
        max_iters: step_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed.wrapping_add(7_919),
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(&work.pump_lb, &work.pump_ub, Some(cur_basis), &lp_cfg);
    *lp_iters_used += sol.iters;
    (sol.status == LpStatus::Optimal)
        .then(|| verify_pump_candidate(ctx, &sol.primal))
        .flatten()
}

/// Deterministic Objective / Pure Feasibility Pump operating via warm-started Dual Simplex.
pub(super) fn try_feasibility_pump(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    max_pump_iters: usize,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let n = ctx.lp.num_cols;
    if n == 0 || ctx.budget.is_stopped() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }
    let int_cols: Vec<usize> = (0..n)
        .filter(|&j| {
            matches!(
                ctx.reduced.vars[j].var_type,
                VarType::Binary | VarType::Integer
            ) && (ctx.cur_ub[j] - ctx.cur_lb[j]) > 1e-9
        })
        .collect();
    if int_cols.is_empty() {
        return None;
    }

    let (mut cur_x, mut cur_basis) = (ctx.lp_primal.to_vec(), ctx.basis.clone());
    let mut x_tilde = cur_x.clone();
    let mut work = PumpWork::new(ctx);
    let mut seen_hashes = Vec::with_capacity(max_pump_iters);
    let mut rng = ctx.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let init_alpha = if ctx.seed & 1 == 0 { 0.35_f64 } else { 0.0_f64 };
    let (mut alpha, mut stall_count, mut prev_l1) = (init_alpha, 0u32, f64::INFINITY);
    let has_continuous = int_cols.len() < n;
    let mut repair_attempts = 0u8;

    for pump_iter in 0..max_pump_iters {
        if ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }
        let (max_frac, l1_dist, hash) =
            round_and_hash_integers(&cur_x, ctx.cur_lb, ctx.cur_ub, &int_cols, &mut x_tilde);
        if max_frac <= INT_TOL
            && let Some(found) = verify_pump_candidate(ctx, &cur_x)
        {
            return Some(found);
        }
        if !has_continuous
            && l1_dist <= 2.5
            && let Some(found) = verify_pump_candidate(ctx, &x_tilde)
        {
            return Some(found);
        }
        if has_continuous && l1_dist <= 1.0 && repair_attempts < 3 {
            repair_attempts += 1;
            if let Some(found) = try_fixed_int_lp_repair(
                ctx,
                lp_solver,
                &mut work,
                &x_tilde,
                &int_cols,
                &cur_basis,
                lp_iters_used,
            ) {
                return Some(found);
            }
        }

        let is_cycle = seen_hashes.contains(&hash);
        if is_cycle || (pump_iter > 0 && l1_dist >= prev_l1 - 1e-5) {
            stall_count += 1;
            if is_cycle || stall_count >= 2 {
                let strong = stall_count >= 3;
                perturb_rounded_vector(ctx, &cur_x, &int_cols, strong, &mut rng, &mut x_tilde);
                if strong {
                    (stall_count, alpha) = (0, 0.0);
                }
            }
        } else {
            stall_count = 0;
        }
        seen_hashes.push(hash);
        prev_l1 = l1_dist;

        work.prepare_step(ctx, &cur_x, &x_tilde, &int_cols, alpha);
        alpha *= 0.80;

        let Some(sol) = solve_pump_lp(ctx, lp_solver, &work, &cur_basis, pump_iter, lp_iters_used)
        else {
            break;
        };
        cur_x = sol.primal;
        cur_basis = sol.basis;
    }

    let (max_frac, _, _) =
        round_and_hash_integers(&cur_x, ctx.cur_lb, ctx.cur_ub, &int_cols, &mut x_tilde);
    (max_frac <= INT_TOL)
        .then(|| verify_pump_candidate(ctx, &cur_x))
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::search::types::compute_var_locks;

    #[test]
    fn feasibility_pump_finds_verified_feasible_on_equality_mip() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 4.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 3.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 2.0,
            },
            Variable {
                name: "y".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 4.0,
                obj: 1.0,
            },
            Variable {
                name: "z".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 3.0,
                obj: 0.5,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "sos1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "bal".to_string(),
                sense: RowSense::Eq,
                lhs: 5.0,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                vals: vec![2.0, 3.0, 4.0, 1.0, -1.0],
            },
        ];
        let prob = MipProblem::new(
            "fp_eq_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);
        let (down_locks, up_locks) = compute_var_locks(&lp);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);

        let ctx = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &down_locks,
            up_locks: &up_locks,
            budget: Budget::unbounded(),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 800,
        };
        let mut iters1 = 0u64;
        let res1 = try_feasibility_pump(&ctx, &mut solver, 20, &mut iters1);
        let mut iters2 = 0u64;
        let mut solver2 = DualSimplexSolver::new(&lp, true);
        let res2 = try_feasibility_pump(&ctx, &mut solver2, 20, &mut iters2);
        assert!(res1.is_some(), "FP must find feasible on equality MIP");
        assert_eq!(res1, res2, "FP must be deterministic for fixed seed");
        if let Some((_, sol)) = res1 {
            assert!(verify_original_solution(&prob, &sol).is_some());
        }
    }

    #[test]
    fn feasibility_pump_pulls_interior_general_integers_toward_rounded_target() {
        let vars = vec![
            Variable {
                name: "y0".into(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
            Variable {
                name: "y1".into(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "sum".into(),
            sense: RowSense::Eq,
            lhs: 7.0,
            rhs: 7.0,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![1.0, 1.0],
        }];
        let prob = MipProblem::new(
            "fp_interior_gen_int".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: 2,
            reduced_to_orig: vec![0, 1],
            fixed_values: vec![None; 2],
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);
        let (down_locks, up_locks) = compute_var_locks(&lp);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        let ctx = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &down_locks,
            up_locks: &up_locks,
            budget: Budget::unbounded(),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 400,
        };

        // Suppose LP sits at (3.4, 3.6) and perturbed target is interior (4.0, 3.0).
        // y0 < 4.0 must get negative objective weight (-1.0) and pump_ub = 4.0;
        // y1 > 3.0 must get positive objective weight (+1.0) and pump_lb = 3.0.
        let mut work = PumpWork::new(&ctx);
        work.prepare_step(&ctx, &[3.4, 3.6], &[4.0, 3.0], &[0, 1], 0.0);
        assert!(
            (work.fp_obj[0] - (-1.0)).abs() < 1e-12,
            "interior y0 < target must get -1.0 pull, got {}",
            work.fp_obj[0]
        );
        assert!((work.pump_ub[0] - 4.0).abs() < 1e-12);
        assert!(
            (work.fp_obj[1] - 1.0).abs() < 1e-12,
            "interior y1 > target must get +1.0 pull, got {}",
            work.fp_obj[1]
        );
        assert!((work.pump_lb[1] - 3.0).abs() < 1e-12);
    }
}
