use crate::budget::Timer;
use crate::cuts::clique::{CliqueGraph, separate_clique_cuts};
use crate::cuts::cmir::separate_cmir_cuts_root;
use crate::cuts::cover::separate_knapsack_cover_cuts;
use crate::cuts::flow_cover::separate_flow_cover_cuts;
use crate::cuts::gmi::separate_gmi_and_strong_cg_cuts;
use crate::cuts::implied_bound::{ImpliedBoundTable, separate_implied_bound_cuts};
use crate::cuts::manage::clique_cap_reached;
use crate::cuts::mcf::separate_mcf_cuts;
use crate::cuts::mcf_graph::McfGraph;
use crate::cuts::pool::CutContext;
use crate::cuts::zero_half::separate_zero_half_cuts;
use crate::cuts::{Cut, CutEnv, RootCutPrecomp, verify_cuts_paranoia};
use crate::lp::{Basis, LpProblem};
use crate::stats::SubsystemTelemetry;
use crate::toggles::Component;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const NUM_FAMILIES: usize = 8;
pub(super) const MAX_GMI_WORK_FRAC: f64 = 0.85;

#[derive(Clone, Copy)]
enum SepFamily {
    Cmir = 0,
    FlowCover = 1,
    KnapsackCover = 2,
    Clique = 3,
    ImpliedBound = 4,
    ZeroHalf = 5,
    Mcf = 6,
    Gmi = 7,
}

impl SepFamily {
    const fn canonical_idx(self) -> usize {
        self as usize
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Cmir => Component::Cmir.as_str(),
            Self::FlowCover => Component::FlowCover.as_str(),
            Self::KnapsackCover => Component::KnapsackCover.as_str(),
            Self::Clique => "clique",
            Self::ImpliedBound => "implied_bound",
            Self::ZeroHalf => Component::ZeroHalf.as_str(),
            Self::Mcf => Component::McfCuts.as_str(),
            Self::Gmi => Component::Gmi.as_str(),
        }
    }

    const fn paranoia_label(self) -> &'static str {
        match self {
            Self::Cmir => "root_cut_cmir",
            Self::FlowCover => "root_cut_flow_cover",
            Self::KnapsackCover => "root_cut_knapsack_cover",
            Self::Clique => "root_cut_clique",
            Self::ImpliedBound => "root_cut_implied_bound",
            Self::ZeroHalf => "root_cut_zero_half",
            Self::Mcf => "root_cut_mcf",
            Self::Gmi => "root_cut_gmi",
        }
    }
}

struct SepOutcome {
    family: &'static str,
    label: &'static str,
    cuts: Vec<Cut>,
    work: u64,
    elapsed_s: f64,
}

#[derive(Clone, Copy)]
struct SepInputs<'a> {
    ctx: &'a CutContext<'a>,
    clique_graph: &'a CliqueGraph,
    implied_bounds: &'a ImpliedBoundTable,
    mcf_graph: &'a McfGraph,
    basis: &'a Basis,
    enable_strong_cg: bool,
}

fn run_single_family(fam: SepFamily, inputs: SepInputs<'_>) -> SepOutcome {
    let t = Timer::start();
    let mut cuts = Vec::new();
    let mut work = 0u64;
    {
        let _collect = crate::work::WorkCollect::new(&mut work);
        match fam {
            SepFamily::Cmir => separate_cmir_cuts_root(inputs.ctx, &mut cuts),
            SepFamily::FlowCover => separate_flow_cover_cuts(inputs.ctx, &mut cuts),
            SepFamily::KnapsackCover => separate_knapsack_cover_cuts(inputs.ctx, &mut cuts),
            SepFamily::Clique => separate_clique_cuts(inputs.ctx, inputs.clique_graph, &mut cuts),
            SepFamily::ImpliedBound => {
                separate_implied_bound_cuts(inputs.ctx, inputs.implied_bounds, &mut cuts);
            }
            SepFamily::ZeroHalf => separate_zero_half_cuts(inputs.ctx, &mut cuts),
            SepFamily::Mcf => separate_mcf_cuts(inputs.ctx, inputs.mcf_graph, &mut cuts),
            SepFamily::Gmi => separate_gmi_and_strong_cg_cuts(
                inputs.ctx,
                inputs.basis,
                inputs.enable_strong_cg,
                &mut cuts,
            ),
        }
    }
    let name = fam.name();
    for cut in &mut cuts {
        if cut.family.is_empty() {
            cut.family = name;
        }
    }
    SepOutcome {
        family: name,
        label: fam.paranoia_label(),
        cuts,
        work,
        elapsed_s: t.elapsed_s(),
    }
}

fn merge_family_outcome(
    env: &CutEnv<'_>,
    outcome: SepOutcome,
    pool: &mut Vec<Cut>,
    telemetry: &mut SubsystemTelemetry,
) {
    verify_cuts_paranoia(env, &outcome.cuts, outcome.label);
    crate::work::add(outcome.work.max(1));
    if outcome.family == Component::Gmi.as_str() {
        let scg_name = Component::StrongCg.as_str();
        let scg_cnt = outcome.cuts.iter().filter(|c| c.family == scg_name).count() as u64;
        let gmi_cnt = (outcome.cuts.len() as u64).saturating_sub(scg_cnt);
        telemetry.record_cut_generated(outcome.family, gmi_cnt, outcome.elapsed_s);
        if scg_cnt > 0 {
            telemetry.record_cut_generated(scg_name, scg_cnt, 0.0);
        }
    } else {
        telemetry.record_cut_generated(
            outcome.family,
            outcome.cuts.len() as u64,
            outcome.elapsed_s,
        );
    }
    pool.extend(outcome.cuts);
}

fn run_serial_cut_pool(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    inputs: SepInputs<'_>,
    work_frac: f64,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<Cut> {
    let toggles = &env.cut_cfg.toggles;
    let active_cuts = inputs.ctx.lp.num_rows.saturating_sub(pre.orig_num_rows);
    let non_gmi = [
        (SepFamily::Cmir, toggles.is_enabled(Component::Cmir)),
        (
            SepFamily::FlowCover,
            toggles.is_enabled(Component::FlowCover),
        ),
        (
            SepFamily::KnapsackCover,
            toggles.is_enabled(Component::KnapsackCover),
        ),
        (
            SepFamily::Clique,
            toggles.is_enabled(Component::CliqueCuts)
                && !clique_cap_reached(pre.orig_num_rows, active_cuts),
        ),
        (
            SepFamily::ImpliedBound,
            toggles.is_enabled(Component::ImpliedBoundCuts),
        ),
        (SepFamily::ZeroHalf, toggles.is_enabled(Component::ZeroHalf)),
        (
            SepFamily::Mcf,
            toggles.is_enabled(Component::McfCuts) && !pre.mcf_graph.is_empty(),
        ),
    ];
    let mut pool = Vec::new();
    for (fam, enabled) in non_gmi {
        if enabled {
            let outcome = run_single_family(fam, inputs);
            merge_family_outcome(env, outcome, &mut pool, telemetry);
        }
    }
    if work_frac < MAX_GMI_WORK_FRAC && toggles.is_enabled(Component::Gmi) {
        let outcome = run_single_family(SepFamily::Gmi, inputs);
        merge_family_outcome(env, outcome, &mut pool, telemetry);
    }
    pool
}

fn build_parallel_schedule(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    lp: &LpProblem,
    work_frac: f64,
) -> Vec<SepFamily> {
    let toggles = &env.cut_cfg.toggles;
    let active_cuts = lp.num_rows.saturating_sub(pre.orig_num_rows);
    let candidates = [
        (SepFamily::Cmir, toggles.is_enabled(Component::Cmir)),
        (
            SepFamily::Gmi,
            toggles.is_enabled(Component::Gmi) && work_frac < MAX_GMI_WORK_FRAC,
        ),
        (
            SepFamily::Mcf,
            toggles.is_enabled(Component::McfCuts) && !pre.mcf_graph.is_empty(),
        ),
        (SepFamily::ZeroHalf, toggles.is_enabled(Component::ZeroHalf)),
        (
            SepFamily::FlowCover,
            toggles.is_enabled(Component::FlowCover),
        ),
        (
            SepFamily::KnapsackCover,
            toggles.is_enabled(Component::KnapsackCover),
        ),
        (
            SepFamily::Clique,
            toggles.is_enabled(Component::CliqueCuts)
                && !clique_cap_reached(pre.orig_num_rows, active_cuts),
        ),
        (
            SepFamily::ImpliedBound,
            toggles.is_enabled(Component::ImpliedBoundCuts),
        ),
    ];
    candidates
        .into_iter()
        .filter_map(|(fam, enabled)| enabled.then_some(fam))
        .collect()
}

pub(super) fn separate_cut_pool_dispatch(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    lp: &LpProblem,
    basis: &Basis,
    cur_primal: &[f64],
    work_frac: f64,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<Cut> {
    let ctx = CutContext {
        lp,
        primal: cur_primal,
        is_int: &pre.is_int,
        is_bin: &pre.is_bin,
        row_is_int_slack: &pre.row_is_int_slack,
        vubs: &pre.vubs,
        orig_num_rows: pre.orig_num_rows,
        max_cut_nnz: pre.max_cut_nnz,
    };
    let inputs = SepInputs {
        ctx: &ctx,
        clique_graph: &pre.clique_graph,
        implied_bounds: &pre.implied_bounds,
        mcf_graph: &pre.mcf_graph,
        basis,
        enable_strong_cg: env.cut_cfg.toggles.is_enabled(Component::StrongCg),
    };
    let threads = env.cut_cfg.threads.max(1);
    if threads <= 1 {
        return run_serial_cut_pool(env, pre, inputs, work_frac, telemetry);
    }

    let schedule = build_parallel_schedule(env, pre, lp, work_frac);
    if schedule.len() <= 1 {
        return run_serial_cut_pool(env, pre, inputs, work_frac, telemetry);
    }

    let slots: Vec<Mutex<Option<SepOutcome>>> =
        (0..NUM_FAMILIES).map(|_| Mutex::new(None)).collect();
    let next_task = AtomicUsize::new(0);
    let worker_count = threads.min(schedule.len());
    let run_worker = || loop {
        let idx = next_task.fetch_add(1, Ordering::Relaxed);
        let Some(&fam) = schedule.get(idx) else {
            break;
        };
        let outcome = run_single_family(fam, inputs);
        if let Ok(mut slot) = slots[fam.canonical_idx()].lock() {
            *slot = Some(outcome);
        }
    };

    std::thread::scope(|scope| {
        for _ in 1..worker_count {
            scope.spawn(run_worker);
        }
        run_worker();
    });

    let mut pool = Vec::new();
    for slot in slots {
        if let Ok(mut guard) = slot.into_inner()
            && let Some(outcome) = guard.take()
        {
            merge_family_outcome(env, outcome, &mut pool, telemetry);
        }
    }
    pool
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::cuts::{CutConfig, run_root_cut_loop};
    use crate::index::ColIdx;
    use crate::lp::solve_lp;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::work::WorkSession;

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    fn make_multi_family_cut_mip() -> MipProblem {
        let mut vars = Vec::new();
        for j in 0..8u32 {
            vars.push(Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -f64::from(10 - j),
            });
        }
        for k in 0..4u32 {
            vars.push(Variable {
                name: format!("y{k}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -1.5,
            });
        }
        let rows = vec![
            le_row(
                "knap1",
                &[0, 1, 2, 3, 4, 5],
                &[7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
                11.0,
            ),
            le_row(
                "knap2",
                &[2, 3, 4, 5, 6, 7],
                &[5.0, 5.0, 4.0, 4.0, 3.0, 3.0],
                9.0,
            ),
            le_row("clq1", &[0, 1], &[1.0, 1.0], 1.0),
            le_row("clq2", &[1, 2], &[1.0, 1.0], 1.0),
            le_row("clq3", &[0, 2], &[1.0, 1.0], 1.0),
            le_row("vub0", &[8, 0], &[1.0, -4.0], 0.0),
            le_row("vub1", &[9, 1], &[1.0, -4.0], 0.0),
            le_row("vub2", &[10, 2], &[1.0, -4.0], 0.0),
            le_row("vub3", &[11, 3], &[1.0, -4.0], 0.0),
            le_row("flow", &[8, 9, 10, 11], &[1.0, 1.0, 1.0, 1.0], 7.5),
            le_row("zh1", &[4, 5, 6, 7], &[2.0, 2.0, 2.0, 2.0], 3.0),
        ];
        MipProblem::new(
            "par_sep_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn assert_cuts_bit_identical(a: &[Cut], b: &[Cut], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: cut count mismatch");
        for (idx, (ca, cb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(ca.family, cb.family, "{label}[{idx}]: family mismatch");
            assert_eq!(ca.cols, cb.cols, "{label}[{idx}]: cols mismatch");
            assert_eq!(
                ca.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                cb.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}[{idx}]: vals mismatch"
            );
            assert_eq!(
                ca.rhs.to_bits(),
                cb.rhs.to_bits(),
                "{label}[{idx}]: rhs mismatch"
            );
            assert_eq!(
                ca.efficacy.to_bits(),
                cb.efficacy.to_bits(),
                "{label}[{idx}]: efficacy mismatch"
            );
            assert_eq!(
                ca.norm.to_bits(),
                cb.norm.to_bits(),
                "{label}[{idx}]: norm mismatch"
            );
        }
    }

    #[test]
    fn parallel_root_cut_separation_is_bit_identical_to_serial() {
        let prob = make_multi_family_cut_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let root_sol = solve_lp(&base_lp, &crate::lp::LpConfig::default());
        assert_eq!(root_sol.status, crate::lp::LpStatus::Optimal);

        let run_pool = |threads: usize| {
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let pre = RootCutPrecomp::build(&prob, &base_lp, base_lp.num_rows, &cut_cfg.toggles);
            assert!(pre.is_some(), "expected integer precomp");
            let Some(pre) = pre else {
                return (Vec::new(), 0);
            };
            let mut tel = SubsystemTelemetry::default();
            let session = WorkSession::new(None);
            let cuts = separate_cut_pool_dispatch(
                &env,
                &pre,
                &base_lp,
                &root_sol.basis,
                &root_sol.primal,
                0.0,
                &mut tel,
            );
            (cuts, session.elapsed())
        };

        let (cuts1, work1) = run_pool(1);
        assert!(
            cuts1.len() >= 3,
            "expected multi-family cuts, got {}",
            cuts1.len()
        );
        for threads in [2usize, 4usize] {
            let (cuts_t, work_t) = run_pool(threads);
            assert_cuts_bit_identical(&cuts1, &cuts_t, &format!("pool_t{threads}"));
            assert_eq!(work1, work_t, "work mismatch on threads={threads}");
        }

        let run_loop = |threads: usize| {
            let mut lp = base_lp.clone();
            let mut basis = root_sol.basis.clone();
            let mut iters = 0u64;
            let mut tel = SubsystemTelemetry::default();
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let session = WorkSession::new(None);
            let applied = run_root_cut_loop(
                &env,
                &mut lp,
                &mut basis,
                &root_sol.primal,
                &mut iters,
                &mut tel,
            );
            (applied, iters, session.elapsed(), lp)
        };

        let (app1, it1, w1, lp1) = run_loop(1);
        assert!(app1 > 0, "expected root cut loop to apply cuts");
        for threads in [2usize, 4usize] {
            let (app_t, it_t, w_t, lp_t) = run_loop(threads);
            assert_eq!(app1, app_t);
            assert_eq!(it1, it_t);
            assert_eq!(w1, w_t);
            assert_eq!(lp1.num_rows, lp_t.num_rows);
            assert_eq!(lp1.row_cols, lp_t.row_cols);
            assert_eq!(
                lp1.row_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lp_t.row_vals
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                lp1.row_rhs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lp_t.row_rhs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    fn make_mcf_cut_mip() -> MipProblem {
        let eq_row = |name: &str, cols: &[u32], vals: &[f64], rhs: f64| ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        };
        let cont = |name: &str| Variable {
            name: name.into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 5.0,
            obj: 0.0,
        };
        let bin = |name: &str, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let vars = vec![
            cont("f1a"),
            cont("f1b"),
            cont("f2a"),
            cont("f2b"),
            bin("ya", 10.0),
            bin("yb", 15.0),
        ];
        let rows = vec![
            eq_row("c1_s", &[0, 1], &[1.0, 1.0], 3.0),
            eq_row("c1_t", &[0, 1], &[-1.0, -1.0], -3.0),
            eq_row("c2_s", &[2, 3], &[1.0, 1.0], 4.0),
            eq_row("c2_t", &[2, 3], &[-1.0, -1.0], -4.0),
            le_row("cap_a", &[0, 2, 4], &[1.0, 1.0, -5.0], 0.0),
            le_row("cap_b", &[1, 3, 5], &[1.0, 1.0, -5.0], 0.0),
        ];
        MipProblem::new(
            "par_sep_mcf".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn parallel_root_cut_separation_includes_mcf_bit_identically() {
        let prob = make_mcf_cut_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let root_sol = solve_lp(&base_lp, &crate::lp::LpConfig::default());
        assert_eq!(root_sol.status, crate::lp::LpStatus::Optimal);

        let run_pool = |threads: usize| {
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let pre = RootCutPrecomp::build(&prob, &base_lp, base_lp.num_rows, &cut_cfg.toggles);
            assert!(pre.is_some());
            let Some(pre) = pre else {
                return (Vec::new(), 0);
            };
            assert!(
                !pre.mcf_graph.is_empty(),
                "expected MCF graph on multi-commodity instance"
            );
            let mut tel = SubsystemTelemetry::default();
            let session = WorkSession::new(None);
            let cuts = separate_cut_pool_dispatch(
                &env,
                &pre,
                &base_lp,
                &root_sol.basis,
                &root_sol.primal,
                0.0,
                &mut tel,
            );
            (cuts, session.elapsed())
        };

        let (cuts1, work1) = run_pool(1);
        assert!(
            cuts1
                .iter()
                .any(|c| c.family == Component::McfCuts.as_str()),
            "expected MCF cuts in pool"
        );
        for threads in [2usize, 4usize] {
            let (cuts_t, work_t) = run_pool(threads);
            assert_cuts_bit_identical(&cuts1, &cuts_t, &format!("mcf_pool_t{threads}"));
            assert_eq!(work1, work_t, "mcf work mismatch on threads={threads}");
        }
    }

    #[test]
    fn gmi_separation_skips_deterministically_at_work_fraction_threshold() {
        let prob = make_multi_family_cut_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let root_sol = solve_lp(&base_lp, &crate::lp::LpConfig::default());
        assert_eq!(root_sol.status, crate::lp::LpStatus::Optimal);

        let run_at_frac = |threads: usize, work_frac: f64| {
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let pre = RootCutPrecomp::build(&prob, &base_lp, base_lp.num_rows, &cut_cfg.toggles);
            assert!(pre.is_some());
            let Some(pre) = pre else {
                return Vec::new();
            };
            let mut tel = SubsystemTelemetry::default();
            let _session = WorkSession::new(None);
            separate_cut_pool_dispatch(
                &env,
                &pre,
                &base_lp,
                &root_sol.basis,
                &root_sol.primal,
                work_frac,
                &mut tel,
            )
        };

        let below_t1 = run_at_frac(1, 0.84);
        let below_t2 = run_at_frac(2, 0.84);
        assert!(
            below_t1.iter().any(|c| c.family == Component::Gmi.as_str()),
            "expected GMI cuts below MAX_GMI_WORK_FRAC"
        );
        assert_cuts_bit_identical(&below_t1, &below_t2, "gmi_below_085");

        let at_t1 = run_at_frac(1, 0.85);
        let at_t2 = run_at_frac(2, 0.85);
        assert!(
            !at_t1.iter().any(|c| c.family == Component::Gmi.as_str()),
            "expected GMI cuts to be skipped at work_frac == 0.85"
        );
        assert!(
            !at_t1.is_empty(),
            "expected non-GMI cuts to still be generated when GMI is skipped"
        );
        assert_cuts_bit_identical(&at_t1, &at_t2, "gmi_at_085");
    }
}
