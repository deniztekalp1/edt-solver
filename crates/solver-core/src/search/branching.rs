//! Reliability branching with deterministic serial/parallel strong branching and VSIDS hybrid scoring.

use crate::budget::{Budget, Timer};
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpSolution, LpStatus};
use crate::problem::{MipProblem, ObjSense};
use crate::search::conflict::ConflictPool;
use crate::search::types::{BranchDir, Pseudocosts, gap_closed, to_min_obj};
use crate::search::{INT_TOL, STRONG_BRANCH_ITER_LIMIT, STRONG_BRANCH_MAX_CANDS};
use crate::stats::SubsystemTelemetry;

pub(super) enum BranchChoice {
    Branch(usize),
    DomainFixed {
        var: usize,
        is_lower: bool,
        bound: f64,
    },
    Infeasible,
    AllIntegral,
}

/// Bundled context for [`select_branching_var`].
pub(super) struct BranchCtx<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) node_lb: &'a [f64],
    pub(super) node_ub: &'a [f64],
    pub(super) primal: &'a [f64],
    pub(super) basis: &'a Basis,
    pub(super) int_vars: &'a [usize],
    pub(super) conflicts: &'a ConflictPool,
    pub(super) parent_min_obj: f64,
    pub(super) inc_min_obj: Option<f64>,
    pub(super) enable_strong_branching: bool,
    pub(super) depth: u32,
    pub(super) seed: u64,
    pub(super) threads: usize,
    pub(super) budget: Budget,
}

pub(super) struct BranchMut<'a> {
    pub(super) lp_solver: &'a mut DualSimplexSolver,
    pub(super) sb_lb: &'a mut [f64],
    pub(super) sb_ub: &'a mut [f64],
    pub(super) pseudocosts: &'a mut Pseudocosts,
    pub(super) lp_iters: &'a mut u64,
    pub(super) sb_lp_iters: &'a mut u64,
    pub(super) telemetry: &'a mut SubsystemTelemetry,
}

/// Selects the next branching variable using hybrid pseudocost + VSIDS scoring and reliability strong branching.
pub(super) fn select_branching_var(ctx: &BranchCtx<'_>, state: &mut BranchMut<'_>) -> BranchChoice {
    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut max_pscore = 0.0_f64;
    for &j in ctx.int_vars {
        let x = ctx.primal[j];
        let f_down = x - x.floor();
        let f_up = x.ceil() - x;
        if f_down.min(f_up) > INT_TOL {
            let pscore = state.pseudocosts.product_score(j, f_down);
            max_pscore = max_pscore.max(pscore);
            fracs.push((j, f_down, pscore));
        }
    }
    if fracs.is_empty() {
        return BranchChoice::AllIntegral;
    }

    if ctx.conflicts.max_activity > 0.0 {
        let vsids_weight = if max_pscore > 1e-6 {
            0.15 * max_pscore
        } else {
            1.0
        };
        for item in &mut fracs {
            item.2 += vsids_weight * ctx.conflicts.normalized_activity(item.0);
        }
    }

    fracs.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| (a.1 - 0.5).abs().total_cmp(&(b.1 - 0.5).abs()))
            .then_with(|| a.0.cmp(&b.0))
    });

    if ctx.enable_strong_branching
        && ctx.budget.remaining_secs() > 0.05
        && !ctx.budget.lp_iters_exceeded(*state.lp_iters)
        && fracs.len() > 1
    {
        let max_cands = if ctx.depth == 0 {
            STRONG_BRANCH_MAX_CANDS + 4
        } else {
            STRONG_BRANCH_MAX_CANDS
        };
        let mut sb_cands: Vec<(usize, f64)> = fracs
            .iter()
            .filter(|&&(j, _, _)| state.pseudocosts.is_unreliable(j))
            .take(max_cands)
            .map(|&(j, fd, _)| (j, fd))
            .collect();
        if sb_cands.is_empty() && ctx.depth == 0 {
            sb_cands = fracs.iter().take(4).map(|&(j, fd, _)| (j, fd)).collect();
        }

        if !sb_cands.is_empty() {
            let sb_t0 = Timer::start();
            let sb_iters_before = *state.sb_lp_iters;
            state.telemetry.search.strong_branch_calls += 1;
            let res = if ctx.threads > 1 && sb_cands.len() >= 2 {
                run_parallel_strong_branching(ctx, state, &sb_cands)
            } else {
                run_serial_strong_branching(ctx, state, &sb_cands)
            };
            state.telemetry.search.strong_branch_time_s += sb_t0.elapsed_s();
            state.telemetry.search.strong_branch_lp_iters +=
                state.sb_lp_iters.saturating_sub(sb_iters_before);
            if let Some(choice) = res {
                return choice;
            }
        }
    }

    BranchChoice::Branch(fracs[0].0)
}

enum SbEval {
    Immediate(BranchChoice),
    Score(f64),
}

fn score_sb_pair(
    sense: ObjSense,
    ctx: &BranchCtx<'_>,
    pseudocosts: &mut Pseudocosts,
    j: usize,
    f_down: f64,
    sol_d: &LpSolution,
    sol_u: &LpSolution,
) -> SbEval {
    let x = ctx.primal[j];
    let (fl, cl) = (x.floor(), x.ceil());
    let f_up = 1.0 - f_down;
    let is_pruned = |sol: &LpSolution| {
        sol.status == LpStatus::Infeasible
            || sol.status == LpStatus::DualCutoff
            || (sol.status == LpStatus::Optimal
                && ctx.inc_min_obj.is_some_and(|inc| {
                    sol.safe_dual_bound
                        .is_some_and(|db| gap_closed(inc, db.to_min(sense).value()))
                }))
    };

    let down_pruned = is_pruned(sol_d);
    let up_pruned = is_pruned(sol_u);
    if down_pruned && up_pruned {
        return SbEval::Immediate(BranchChoice::Infeasible);
    }
    if down_pruned {
        return SbEval::Immediate(BranchChoice::DomainFixed {
            var: j,
            is_lower: true,
            bound: cl,
        });
    }
    if up_pruned {
        return SbEval::Immediate(BranchChoice::DomainFixed {
            var: j,
            is_lower: false,
            bound: fl,
        });
    }

    let gain = |sol: &LpSolution| {
        if matches!(sol.status, LpStatus::Optimal | LpStatus::IterationLimit) {
            (to_min_obj(sense, sol.obj_value) - ctx.parent_min_obj).max(0.0)
        } else {
            0.0
        }
    };
    let gain_d = gain(sol_d);
    let gain_u = gain(sol_u);
    if sol_d.status == LpStatus::Optimal {
        pseudocosts.record(j, BranchDir::Down, gain_d, f_down);
    }
    if sol_u.status == LpStatus::Optimal {
        pseudocosts.record(j, BranchDir::Up, gain_u, f_up);
    }

    let base_score = gain_d.max(1e-6) * gain_u.max(1e-6);
    let score = if base_score <= 1e-11 && ctx.conflicts.max_activity > 0.0 {
        base_score + 1e-9 * ctx.conflicts.normalized_activity(j)
    } else {
        base_score
    };
    SbEval::Score(score)
}

struct ParSbProbe {
    cand_idx: usize,
    col: usize,
    f_down: f64,
    sol_d: LpSolution,
    sol_u: Option<LpSolution>,
}

fn eval_sb_worker_bucket(
    bucket: Vec<(usize, usize, f64)>,
    base_solver_ref: &DualSimplexSolver,
    ctx: &BranchCtx<'_>,
    worker_iter_cap: Option<u64>,
) -> Vec<ParSbProbe> {
    let mut w_solver = base_solver_ref.clone();
    let mut w_lb = ctx.node_lb.to_vec();
    let mut w_ub = ctx.node_ub.to_vec();
    let mut w_used = 0u64;
    let mut out = Vec::with_capacity(bucket.len());

    for (c_idx, j, f_down) in bucket {
        let down_cap = match worker_iter_cap {
            Some(cap) => cap.saturating_sub(w_used).min(STRONG_BRANCH_ITER_LIMIT),
            None => STRONG_BRANCH_ITER_LIMIT,
        };
        if down_cap == 0 {
            break;
        }
        let x = ctx.primal[j];
        let (old_l, old_u) = (w_lb[j], w_ub[j]);
        let down_cfg = LpConfig {
            max_iters: down_cap,
            time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
            seed: ctx.seed,
            ..LpConfig::default()
        };
        w_ub[j] = x.floor();
        let sol_d = w_solver.solve_with_bounds(&w_lb, &w_ub, Some(ctx.basis), &down_cfg);
        w_ub[j] = old_u;
        w_used = w_used.saturating_add(sol_d.iters);

        let up_cap = match worker_iter_cap {
            Some(cap) => cap.saturating_sub(w_used).min(STRONG_BRANCH_ITER_LIMIT),
            None => STRONG_BRANCH_ITER_LIMIT,
        };
        if up_cap == 0 {
            out.push(ParSbProbe {
                cand_idx: c_idx,
                col: j,
                f_down,
                sol_d,
                sol_u: None,
            });
            break;
        }
        let up_cfg = LpConfig {
            max_iters: up_cap,
            time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
            seed: ctx.seed,
            ..LpConfig::default()
        };
        w_lb[j] = x.ceil();
        let sol_u = w_solver.solve_with_bounds(&w_lb, &w_ub, Some(ctx.basis), &up_cfg);
        w_lb[j] = old_l;
        w_used = w_used.saturating_add(sol_u.iters);

        out.push(ParSbProbe {
            cand_idx: c_idx,
            col: j,
            f_down,
            sol_d,
            sol_u: Some(sol_u),
        });
    }
    out
}

fn run_parallel_strong_branching(
    ctx: &BranchCtx<'_>,
    state: &mut BranchMut<'_>,
    sb_cands: &[(usize, f64)],
) -> Option<BranchChoice> {
    let n_par = ctx.threads.min(sb_cands.len());
    let worker_iter_cap = match ctx.budget.lp_iter_limit() {
        Some(lim) => {
            let rem = lim.saturating_sub(*state.lp_iters);
            if rem == 0 {
                return None;
            }
            if rem < n_par as u64 {
                return run_serial_strong_branching(ctx, state, sb_cands);
            }
            Some(rem / n_par as u64)
        }
        None => None,
    };

    let mut par_results: Vec<ParSbProbe> = Vec::with_capacity(sb_cands.len());
    let mut cand_buckets: Vec<Vec<(usize, usize, f64)>> = (0..n_par).map(|_| Vec::new()).collect();
    for (c_idx, &(j, f_down)) in sb_cands.iter().enumerate() {
        cand_buckets[c_idx % n_par].push((c_idx, j, f_down));
    }

    let base_solver_ref = &*state.lp_solver;
    let mut worker_failed = false;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_par);
        for bucket in cand_buckets {
            handles.push(s.spawn(move || {
                eval_sb_worker_bucket(bucket, base_solver_ref, ctx, worker_iter_cap)
            }));
        }
        for h in handles {
            match h.join() {
                Ok(mut chunk) => par_results.append(&mut chunk),
                Err(_) => worker_failed = true,
            }
        }
    });
    par_results.sort_by_key(|r| r.cand_idx);

    // Debit all LP iterations and telemetry from every worker before any early decision return.
    for probe in &par_results {
        let mut iters = probe.sol_d.iters;
        state.telemetry.lp.merge(&probe.sol_d.telemetry);
        if let Some(ref sol_u) = probe.sol_u {
            iters += sol_u.iters;
            state.telemetry.lp.merge(&sol_u.telemetry);
        }
        *state.lp_iters += iters;
        *state.sb_lp_iters += iters;
    }
    if worker_failed {
        return None;
    }

    let mut best_sb: Option<(usize, f64)> = None;
    for probe in par_results {
        let Some(sol_u) = probe.sol_u else {
            continue;
        };
        match score_sb_pair(
            ctx.reduced.obj_sense,
            ctx,
            state.pseudocosts,
            probe.col,
            probe.f_down,
            &probe.sol_d,
            &sol_u,
        ) {
            SbEval::Immediate(choice) => return Some(choice),
            SbEval::Score(score) => {
                if best_sb.is_none_or(|(_, bs)| score > bs) {
                    best_sb = Some((probe.col, score));
                }
            }
        }
    }
    best_sb.map(|(j, _)| BranchChoice::Branch(j))
}

fn run_serial_strong_branching(
    ctx: &BranchCtx<'_>,
    state: &mut BranchMut<'_>,
    sb_cands: &[(usize, f64)],
) -> Option<BranchChoice> {
    state.sb_lb.copy_from_slice(ctx.node_lb);
    state.sb_ub.copy_from_slice(ctx.node_ub);
    let node_sb_iter_cap = if ctx.depth == 0 { 800u64 } else { 360u64 };
    let mut node_sb_iters = 0u64;
    let mut no_improve_streak = 0u32;
    let mut best_sb: Option<(usize, f64)> = None;

    for &(j, f_down) in sb_cands {
        if node_sb_iters >= node_sb_iter_cap || no_improve_streak >= 4 {
            break;
        }
        let down_cap = ctx
            .budget
            .remaining_lp_iters(*state.lp_iters, STRONG_BRANCH_ITER_LIMIT as usize)
            as u64;
        if down_cap == 0 {
            break;
        }
        let x = ctx.primal[j];
        let (old_l, old_u) = (state.sb_lb[j], state.sb_ub[j]);
        let down_cfg = LpConfig {
            max_iters: down_cap,
            time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
            seed: ctx.seed,
            ..LpConfig::default()
        };

        state.sb_ub[j] = x.floor();
        let sol_d =
            state
                .lp_solver
                .solve_with_bounds(state.sb_lb, state.sb_ub, Some(ctx.basis), &down_cfg);
        *state.lp_iters += sol_d.iters;
        *state.sb_lp_iters += sol_d.iters;
        node_sb_iters += sol_d.iters;
        state.sb_ub[j] = old_u;

        let up_cap = ctx
            .budget
            .remaining_lp_iters(*state.lp_iters, STRONG_BRANCH_ITER_LIMIT as usize)
            as u64;
        if up_cap == 0 {
            break;
        }
        let up_cfg = LpConfig {
            max_iters: up_cap,
            time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
            seed: ctx.seed,
            ..LpConfig::default()
        };

        state.sb_lb[j] = x.ceil();
        let sol_u =
            state
                .lp_solver
                .solve_with_bounds(state.sb_lb, state.sb_ub, Some(ctx.basis), &up_cfg);
        *state.lp_iters += sol_u.iters;
        *state.sb_lp_iters += sol_u.iters;
        node_sb_iters += sol_u.iters;
        state.sb_lb[j] = old_l;

        match score_sb_pair(
            ctx.reduced.obj_sense,
            ctx,
            state.pseudocosts,
            j,
            f_down,
            &sol_d,
            &sol_u,
        ) {
            SbEval::Immediate(choice) => return Some(choice),
            SbEval::Score(score) => {
                if best_sb.is_none_or(|(_, bs)| score > bs) {
                    best_sb = Some((j, score));
                    no_improve_streak = 0;
                } else {
                    no_improve_streak += 1;
                }
            }
        }
    }
    best_sb.map(|(j, _)| BranchChoice::Branch(j))
}
