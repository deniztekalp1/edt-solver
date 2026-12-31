use crate::index::ColIdx;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus, ProbeParentSnapshot};
use crate::paranoia::DebugSolution;
use crate::problem::VarType;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::BOUND_TOL;
use crate::search::fbbt::FbbtWork;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_reduction::is_var_fixed;
use crate::search::types::SearchOutput;
use crate::types::PrimalBound;

const MIN_PROBE_RC: f64 = 1e-6;
const ROOT_PROBE_MAX_REL_GAP: f64 = 0.15;
const ROOT_PROBE_AT_BOUND_RC_FRAC: f64 = 0.40;
const ROOT_PROBE_MAX_CANDS: usize = 256;
const ROOT_PROBE_MAX_ITERS: usize = 25;
const ROOT_PROBE_MAX_CONSEC_MISS: usize = 8;
const ROOT_PROBE_FBBT_BATCH: usize = 16;
const ROOT_PROBE_MIN_WORK: u64 = 200_000;
const ROOT_PROBE_MAX_WORK: u64 = 4_000_000;

#[derive(Clone, Copy)]
struct NearCutoffCand {
    col: usize,
    at_one: bool,
}

fn select_root_probe_candidates(
    reduced: &crate::problem::MipProblem,
    lp: &LpProblem,
    primal: &[f64],
    reduced_costs: &[f64],
    gap: f64,
) -> Vec<NearCutoffCand> {
    let n = lp
        .num_cols
        .min(reduced.num_vars())
        .min(primal.len())
        .min(reduced_costs.len());
    let min_rc = (gap * ROOT_PROBE_AT_BOUND_RC_FRAC).max(MIN_PROBE_RC);
    let mut at_bound: Vec<(f64, usize, bool)> = Vec::new();

    for j in 0..n {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let (lb, ub) = (lp.col_lb[j], lp.col_ub[j]);
        if lb < -BOUND_TOL || lb > BOUND_TOL || ub < 1.0 - BOUND_TOL || ub > 1.0 + BOUND_TOL {
            continue;
        }
        let (x, rc) = (primal[j], reduced_costs[j]);
        if !x.is_finite() || !rc.is_finite() {
            continue;
        }
        if x <= 1e-5 && rc >= min_rc {
            at_bound.push((rc, j, false));
        } else if x >= 1.0 - 1e-5 && -rc >= min_rc {
            at_bound.push((-rc, j, true));
        }
    }

    at_bound.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    at_bound
        .into_iter()
        .take(ROOT_PROBE_MAX_CANDS)
        .map(|(_, col, at_one)| NearCutoffCand { col, at_one })
        .collect()
}

struct ProbeEnv<'a> {
    env: &'a RootEnv<'a>,
    reduced: &'a crate::problem::MipProblem,
    lp: &'a LpProblem,
    pb: PrimalBound,
    dual_cutoff: Option<f64>,
    min_obj_offset: f64,
    reduced_to_orig: &'a [usize],
    dbg_better: Option<&'a DebugSolution>,
    snap: &'a ProbeParentSnapshot,
    parent_basis: &'a crate::lp::Basis,
}

fn probe_opposite_bound(
    p: &ProbeEnv<'_>,
    lp_solver: &mut DualSimplexSolver,
    bounds: (&mut [f64], &mut [f64]),
    lp_iters: &mut u64,
    cand: NearCutoffCand,
    seed: u64,
) -> bool {
    let max_it = p
        .env
        .budget
        .remaining_lp_iters(*lp_iters, ROOT_PROBE_MAX_ITERS) as u64;
    if max_it == 0 {
        return false;
    }
    let (lb, ub) = bounds;
    let col = cand.col;
    let (old_l, old_u) = (lb[col], ub[col]);
    if cand.at_one {
        ub[col] = 0.0;
    } else {
        lb[col] = 1.0;
    }
    let cfg = LpConfig {
        max_iters: max_it,
        time_limit_s: p.env.budget.lp_time_limit_s(f64::INFINITY),
        seed,
        dual_obj_cutoff: p.dual_cutoff,
        ..LpConfig::default()
    };
    let out = lp_solver.probe_with_snapshot(lb, ub, Some(p.snap), p.parent_basis, &cfg);
    lb[col] = old_l;
    ub[col] = old_u;
    *lp_iters += out.iters;
    out.status == LpStatus::Infeasible
        || out.safe_dual_bound.is_some_and(|db| {
            p.pb.fathoms_min_dual_with_offset(
                db.to_min(p.env.orig_problem.obj_sense).value(),
                p.min_obj_offset,
            )
        })
}

fn apply_binary_probe_fix(
    p: &ProbeEnv<'_>,
    bounds: (&mut [f64], &mut [f64]),
    cand: NearCutoffCand,
) {
    let (lb, ub) = bounds;
    let col = cand.col;
    let (new_l, new_u, label) = if cand.at_one {
        (1.0, ub[col], "root_lp_probe_lb")
    } else {
        (lb[col], 0.0, "root_lp_probe_ub")
    };
    if let Some(dbg) = p.dbg_better {
        dbg.check_var_bound(ColIdx(p.reduced_to_orig[col] as u32), new_l, new_u, label);
    }
    lb[col] = new_l;
    ub[col] = new_u;
}

fn run_probe_loop(
    p_env: &ProbeEnv<'_>,
    lp_solver: &mut DualSimplexSolver,
    fbbt: &mut FbbtWork,
    bounds: (&mut [f64], &mut [f64]),
    lp_iters: &mut u64,
    cands: Vec<NearCutoffCand>,
    meta: (u32, u64),
) -> (usize, bool) {
    let (rc_pass, work_deadline) = meta;
    let (prop_lb, prop_ub) = bounds;
    let mut fixed = 0usize;
    let mut since_fbbt = 0usize;
    let mut consec_miss = 0usize;

    for (idx, cand) in cands.into_iter().enumerate() {
        if consec_miss >= ROOT_PROBE_MAX_CONSEC_MISS
            || crate::work::current() >= work_deadline
            || p_env.env.budget.is_stopped()
            || p_env.env.budget.lp_iters_exceeded(*lp_iters)
        {
            break;
        }
        if is_var_fixed(prop_lb[cand.col], prop_ub[cand.col]) {
            continue;
        }
        let seed = p_env
            .env
            .config
            .seed
            .wrapping_add(u64::from(rc_pass) * 97 + (idx as u64) * 3 + 1);
        if probe_opposite_bound(p_env, lp_solver, (prop_lb, prop_ub), lp_iters, cand, seed) {
            apply_binary_probe_fix(p_env, (prop_lb, prop_ub), cand);
            fixed += 1;
            since_fbbt += 1;
            consec_miss = 0;
            if since_fbbt >= ROOT_PROBE_FBBT_BATCH {
                since_fbbt = 0;
                if !fbbt.propagate_all(p_env.reduced, p_env.lp, prop_lb, prop_ub) {
                    paranoia_assert_node_not_pruned(
                        p_env.dbg_better.is_some(),
                        "root_lp_probe_batch_fbbt",
                    );
                    return (fixed, true);
                }
            }
        } else {
            consec_miss += 1;
        }
    }
    (fixed, false)
}

pub(super) fn run_root_lp_probing(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    prop_bounds: (&mut [f64], &mut [f64]),
    rc_pass: u32,
) -> Result<usize, Box<SearchOutput>> {
    let Some(pb) = st.inc.primal_bound() else {
        return Ok(0);
    };
    if iter.root_sol.status != LpStatus::Optimal
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return Ok(0);
    }
    let Some(exact_db) = iter.root_sol.safe_dual_bound else {
        return Ok(0);
    };
    let min_dual = exact_db.to_min(env.orig_problem.obj_sense).value();
    let inc_min = pb.min_obj();
    let gap = inc_min - min_dual;
    if !gap.is_finite() || gap <= 0.0 || gap > ROOT_PROBE_MAX_REL_GAP * (1.0 + inc_min.abs()) {
        return Ok(0);
    }

    let cands = select_root_probe_candidates(
        &st.reduced,
        &iter.lp,
        &iter.root_sol.primal,
        &iter.root_sol.reduced_costs,
        gap,
    );
    if cands.is_empty() {
        return Ok(0);
    }
    let Some(snap) = iter.lp_solver.capture_probe_snapshot(&iter.root_sol.basis) else {
        return Ok(0);
    };

    let mark = ProfileMark::start();
    let work_cap = iter
        .root_lp_work
        .clamp(ROOT_PROBE_MIN_WORK, ROOT_PROBE_MAX_WORK);
    let work_deadline = crate::work::current().saturating_add(work_cap);
    let dbg_better = st.debug_sol.as_ref().filter(|dbg| {
        st.inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    });
    let p_env = ProbeEnv {
        env,
        reduced: &st.reduced,
        lp: &iter.lp,
        pb,
        dual_cutoff: Some(pb.cut_dual_cutoff()),
        min_obj_offset: st.inc.min_obj_offset(),
        reduced_to_orig: &st.map.reduced_to_orig,
        dbg_better,
        snap: &snap,
        parent_basis: &iter.root_sol.basis,
    };

    let (prop_lb, prop_ub) = prop_bounds;
    let (fixed, fathomed) = run_probe_loop(
        &p_env,
        &mut iter.lp_solver,
        fbbt,
        (prop_lb, prop_ub),
        &mut st.metrics.lp_iters,
        cands,
        (rc_pass, work_deadline),
    );

    iter.lp_solver.restore_probe_snapshot(&snap);
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lp_solver.take_telemetry());

    if fathomed {
        st.metrics
            .profiler
            .record(ProfileComponent::RootRcFix, mark);
        return Err(st.finish_root_bound_closed(&iter.lp, env.budget, true));
    }
    if fixed > 0 {
        st.metrics.telemetry.search.root_probe_fixings += fixed as u64;
        if !fbbt.propagate_all(&st.reduced, &iter.lp, prop_lb, prop_ub) {
            paranoia_assert_node_not_pruned(dbg_better.is_some(), "root_lp_probe_fbbt_pruned");
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, mark);
            return Err(st.finish_root_bound_closed(&iter.lp, env.budget, true));
        }
    }
    st.metrics
        .profiler
        .record(ProfileComponent::RootRcFix, mark);
    Ok(fixed)
}
