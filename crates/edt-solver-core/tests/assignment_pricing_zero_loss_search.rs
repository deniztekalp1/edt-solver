use edt_solver_core::budget::{Budget, clear_interrupt, request_interrupt};
use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing::{
    AssignPricingConfig, AssignPricingStage, run_assignment_pricing_standalone,
};
use edt_solver_core::search::assign_pricing_detect::{
    AssignmentJob, AssignmentModel, JobSense, MachineType, ModelCoverage,
    detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::PricedPattern;
use edt_solver_core::search::assign_pricing_master::{
    CgConfig, MasterSolveCfg, build_master_mip_refs, compute_certified_lb,
    reconstruct_reduced_solution_refs, run_column_generation, seed_initial_columns,
    solve_master_mip,
};
use edt_solver_core::search::assign_pricing_zero_loss::{
    CertifiedSnapshot, ZeroLossSelection, select_zero_loss_patterns,
};
use edt_solver_core::search::assign_pricing_zero_loss_search::{
    MAX_COMPRESSED_JOBS, ZeroLossSearchCfg, ZeroLossSearchResult, search_zero_loss_compressed,
};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::{LpTelemetry, SolveStatus};
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_core::work::{self, WorkSession};
use std::collections::BTreeSet;
use std::sync::RwLock;

static INT_LOCK: RwLock<()> = RwLock::new(());
struct IntReset;
impl Drop for IntReset {
    fn drop(&mut self) {
        clear_interrupt();
    }
}

fn int_read() -> std::sync::RwLockReadGuard<'static, ()> {
    INT_LOCK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn rat(n: i128, d: i128) -> Rat128 {
    Rat128::new(n, d).unwrap_or(Rat128::ZERO)
}

fn synthetic_model(senses: &[JobSense], mults: &[usize], offset: Rat128) -> AssignmentModel {
    let jobs = senses
        .iter()
        .enumerate()
        .map(|(i, &sense)| AssignmentJob {
            job_idx: i,
            row_idx: i,
            sense,
        })
        .collect();
    let machine_types = mults
        .iter()
        .enumerate()
        .map(|(type_id, &multiplicity)| MachineType {
            type_id,
            multiplicity,
            min_card: 0,
            max_card: senses.len(),
            allowed_jobs: Vec::new(),
            resources: Vec::new(),
            physical_machines: Vec::new(),
        })
        .collect();
    AssignmentModel {
        coverage: ModelCoverage::Complete,
        num_vars: 0,
        num_rows: 0,
        base_min_offset: offset,
        fixed_vars: Vec::new(),
        jobs,
        machine_types,
        num_physical_machines: mults.iter().sum(),
    }
}

fn zero_loss_pat(jobs: Vec<usize>, pi: &[Rat128], rc_star: Rat128) -> PricedPattern {
    let exact_cost = jobs
        .iter()
        .fold(rc_star, |acc, &j| acc.checked_add(pi[j]).unwrap_or(acc));
    PricedPattern {
        jobs,
        exact_cost,
        reduced_cost: rc_star,
    }
}

fn verify_master_solution(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    pi: &[Rat128],
    lb_q: Rat128,
    sol: &[f64],
) {
    assert_eq!(sol.len(), pools.iter().map(Vec::len).sum::<usize>());
    let mut cov = vec![0usize; model.jobs.len()];
    let mut obj = model.base_min_offset;
    let mut col = 0usize;
    for (tid, mt) in model.machine_types.iter().enumerate() {
        let mut type_sum = 0usize;
        for &pat in &pools[tid] {
            let v = sol[col];
            col += 1;
            let cnt = v.round();
            assert!((v - cnt).abs() < 1e-9 && cnt >= 0.0, "non-integral y={v}");
            let cnt_u = cnt as usize;
            type_sum += cnt_u;
            if cnt_u > 0 {
                let cnt_i = i64::try_from(cnt_u).unwrap_or(0);
                let term = pat
                    .exact_cost
                    .checked_mul_i64(cnt_i)
                    .unwrap_or(Rat128::ZERO);
                obj = obj.checked_add(term).unwrap_or(obj);
                for &j in &pat.jobs {
                    cov[j] += cnt_u;
                }
            }
        }
        assert_eq!(type_sum, mt.multiplicity);
    }
    for (j, job) in model.jobs.iter().enumerate() {
        match job.sense {
            JobSense::Eq => assert_eq!(cov[j], 1),
            JobSense::Ge if !pi[j].is_zero() => assert_eq!(cov[j], 1),
            JobSense::Ge => assert!(cov[j] >= 1),
        }
    }
    assert_eq!(obj, lb_q);
}

fn master_cfg(seed: u64) -> MasterSolveCfg {
    MasterSolveCfg {
        time_limit_s: 10.0,
        work_limit: Some(2_000_000),
        node_limit: Some(5_000),
        lp_iter_limit: None,
        deterministic: true,
        seed,
        toggles: SolverToggles::default(),
        initial_primal_cutoff: None,
    }
}

type RandCase = (
    AssignmentModel,
    Vec<Vec<PricedPattern>>,
    Vec<Rat128>,
    Rat128,
);

fn build_random_case(rng: &mut Rng, case_idx: usize) -> RandCase {
    let (n_jobs, n_types) = (4 + rng.range(7), 2 + rng.range(3));
    let mults: Vec<usize> = (0..n_types).map(|_| 1 + rng.range(3)).collect();
    let mode = case_idx % 4;
    let senses: Vec<JobSense> = (0..n_jobs)
        .map(|j| match mode {
            0 => JobSense::Eq,
            1 => JobSense::Ge,
            2 => {
                if j % 2 == 0 {
                    JobSense::Eq
                } else {
                    JobSense::Ge
                }
            }
            _ => {
                if rng.range(2) == 0 {
                    JobSense::Eq
                } else {
                    JobSense::Ge
                }
            }
        })
        .collect();
    let pi: Vec<Rat128> = senses
        .iter()
        .map(|&s| match s {
            JobSense::Eq => rat((rng.range(9) as i128) - 2, 2),
            JobSense::Ge if mode == 1 || (mode == 2 && rng.range(2) == 0) => Rat128::ZERO,
            JobSense::Ge => rat(rng.range(4) as i128, 2),
        })
        .collect();
    let rc_stars: Vec<Rat128> = (0..n_types)
        .map(|_| rat((rng.range(7) as i128) - 3, 2))
        .collect();
    let model = synthetic_model(&senses, &mults, rat((rng.range(5) as i128) - 2, 2));
    let lb_q = compute_certified_lb(&model, &pi, &rc_stars).unwrap_or(Rat128::ZERO);

    let mut seen: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); n_types];
    let mut pools: Vec<Vec<PricedPattern>> = vec![Vec::new(); n_types];
    let mut push_pat = |tid: usize, mut jobs: Vec<usize>| {
        jobs.sort_unstable();
        jobs.dedup();
        if seen[tid].insert(jobs.clone()) {
            pools[tid].push(zero_loss_pat(jobs, &pi, rc_stars[tid]));
        }
    };
    if rng.range(100) < 55 {
        let type_of_m: Vec<usize> = mults
            .iter()
            .enumerate()
            .flat_map(|(t, &m)| std::iter::repeat_n(t, m))
            .collect();
        let mut buckets = vec![Vec::new(); type_of_m.len()];
        for j in 0..n_jobs {
            buckets[rng.range(type_of_m.len())].push(j);
            if senses[j] == JobSense::Ge && pi[j].is_zero() && rng.range(3) == 0 {
                buckets[rng.range(type_of_m.len())].push(j);
            }
        }
        for (m, jobs) in buckets.into_iter().enumerate() {
            push_pat(type_of_m[m], jobs);
        }
    }
    for tid in 0..n_types {
        if rng.range(3) == 0 {
            push_pat(tid, Vec::new());
        }
        for _ in 0..(2 + rng.range(8)) {
            let sz = 1 + rng.range(n_jobs.min(4));
            let jobs: Vec<usize> = (0..sz).map(|_| rng.range(n_jobs)).collect();
            push_pat(tid, jobs);
        }
    }
    (model, pools, pi, lb_q)
}

#[test]
fn differential_140_random_models_match_master_mip() {
    let _g = int_read();
    let mut rng = Rng(0x5EED_C0DE_1234_5678);
    let (mut n_found, mut n_infeas, mut n_inconc_ge, mut n_subopt_mip) = (0, 0, 0, 0);
    let cfg = ZeroLossSearchCfg {
        work_cap: 2_000_000,
        max_visits: 100_000,
    };

    for case_idx in 0..140usize {
        let (model, pools, pi, lb_q) = build_random_case(&mut rng, case_idx);
        let has_pos_ge = model
            .jobs
            .iter()
            .any(|j| j.sense == JobSense::Ge && !pi[j.job_idx].is_zero());
        let refs: Vec<Vec<&PricedPattern>> = pools.iter().map(|p| p.iter().collect()).collect();

        let _sess = WorkSession::new(None);
        let res = search_zero_loss_compressed(&model, &refs, &pi, cfg, Budget::unbounded());
        let mip = build_master_mip_refs(&model, &refs, "diff_zero_loss");
        let out = solve_master_mip(&mip, &master_cfg(100 + case_idx as u64));

        match res {
            ZeroLossSearchResult::Found(sol) => {
                n_found += 1;
                verify_master_solution(&model, &refs, &pi, lb_q, &sol);
                assert_eq!(out.stats.status, SolveStatus::Optimal);
                let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
                assert!((obj - lb_q.to_f64_down()).abs() < 1e-6);
            }
            ZeroLossSearchResult::ProvenInfeasible => {
                n_infeas += 1;
                assert!(!has_pos_ge && out.stats.status == SolveStatus::Infeasible);
            }
            ZeroLossSearchResult::Inconclusive => {
                assert!(has_pos_ge);
                n_inconc_ge += 1;
                if out.stats.status == SolveStatus::Optimal {
                    let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
                    assert!(obj > lb_q.to_f64_down() + 1e-6);
                    n_subopt_mip += 1;
                } else {
                    assert_eq!(out.stats.status, SolveStatus::Infeasible);
                }
            }
        }
    }

    assert!(n_found >= 20 && n_infeas >= 20 && n_inconc_ge >= 5 && n_subopt_mip >= 1);
}

#[test]
fn positive_pi_ge_suboptimal_overlap_returns_inconclusive_for_mip_fallback() {
    let _g = int_read();
    let pi_pos = vec![rat(2, 1), rat(1, 1)];
    let m_pos = synthetic_model(&[JobSense::Ge, JobSense::Eq], &[2], Rat128::ZERO);
    let lb_pos = compute_certified_lb(&m_pos, &pi_pos, &[Rat128::ZERO]).unwrap_or(Rat128::ZERO);
    let p_pos = [vec![
        zero_loss_pat(vec![0, 1], &pi_pos, Rat128::ZERO),
        zero_loss_pat(vec![0], &pi_pos, Rat128::ZERO),
    ]];
    let refs_pos: Vec<Vec<&PricedPattern>> = p_pos.iter().map(|v| v.iter().collect()).collect();
    let _sess = WorkSession::new(None);
    assert_eq!(
        search_zero_loss_compressed(
            &m_pos,
            &refs_pos,
            &pi_pos,
            ZeroLossSearchCfg::default(),
            Budget::unbounded()
        ),
        ZeroLossSearchResult::Inconclusive
    );
    let out_pos = solve_master_mip(
        &build_master_mip_refs(&m_pos, &refs_pos, "pos"),
        &master_cfg(999),
    );
    assert_eq!(out_pos.stats.status, SolveStatus::Optimal);
    assert!(out_pos.stats.primal_bound.unwrap_or(0.0) > lb_pos.to_f64_down() + 1.5);
}

fn mk_var(name: String, var_type: VarType, ub: f64, obj: f64) -> Variable {
    Variable {
        name,
        var_type,
        lb: 0.0,
        ub,
        obj,
    }
}

fn run_cg_default(
    model: &AssignmentModel,
    cfg: &AssignPricingConfig,
    seed: u64,
) -> edt_solver_core::search::assign_pricing_master::CgResult {
    let (mut li, mut lt) = (0u64, LpTelemetry::default());
    let cc = CgConfig {
        max_iters: cfg.max_cg_iters,
        max_pool_cols: cfg.max_pool_cols,
        top_k_per_type: 3,
        work_cap: cfg.cg_work_cap,
        seed,
        pricing_limits: cfg.pricing_limits,
    };
    run_column_generation(
        model,
        seed_initial_columns(model, None),
        cc,
        Budget::unbounded(),
        &mut li,
        &mut lt,
        |_| false,
    )
}

fn build_assign_mip(rng: &mut Rng, idx: usize) -> MipProblem {
    let (n_jobs, n_types) = (5 + rng.range(4), 1 + rng.range(2));
    let mults: Vec<usize> = (0..n_types)
        .map(|_| {
            if n_types == 1 {
                2 + rng.range(2)
            } else {
                1 + rng.range(2)
            }
        })
        .collect();
    let n_mach: usize = mults.iter().sum();
    let (mut vars, mut weights, mut caps) = (Vec::new(), Vec::new(), Vec::new());
    for (tid, &mult) in mults.iter().enumerate() {
        let dir: Vec<f64> = (0..n_jobs).map(|_| (1 + rng.range(8)) as f64).collect();
        let w: Vec<f64> = (0..n_jobs).map(|_| (1 + rng.range(5)) as f64).collect();
        let cap = (4 + rng.range(5)) as f64;
        for copy in 0..mult {
            for (j, &c) in dir.iter().enumerate() {
                vars.push(mk_var(
                    format!("x_{tid}_{copy}_{j}"),
                    VarType::Binary,
                    1.0,
                    c,
                ));
            }
            weights.push(w.clone());
            caps.push(cap);
        }
    }
    for m in 0..n_mach {
        vars.push(mk_var(
            format!("s_{m}"),
            VarType::Continuous,
            f64::INFINITY,
            6.0,
        ));
    }
    let mut rows: Vec<ConstraintRow> = (0..n_jobs)
        .map(|j| {
            let ge = idx.is_multiple_of(3) && j % 2 == 1;
            ConstraintRow {
                name: format!("job_{j}"),
                sense: if ge { RowSense::Ge } else { RowSense::Eq },
                lhs: 1.0,
                rhs: if ge { f64::INFINITY } else { 1.0 },
                cols: (0..n_mach)
                    .map(|m| ColIdx((m * n_jobs + j) as u32))
                    .collect(),
                vals: vec![1.0; n_mach],
            }
        })
        .collect();
    for m in 0..n_mach {
        let mut cols: Vec<ColIdx> = (0..n_jobs)
            .map(|j| ColIdx((m * n_jobs + j) as u32))
            .collect();
        let mut vals = weights[m].clone();
        cols.push(ColIdx((n_mach * n_jobs + m) as u32));
        vals.push(-1.0);
        rows.push(ConstraintRow {
            name: format!("ov_{m}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: caps[m],
            cols,
            vals,
        });
    }
    MipProblem::new(
        format!("lift_{idx}"),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[test]
fn differential_full_mip_lifting_and_paranoia_verification() {
    let _g = int_read();
    let mut rng = Rng(0xA11_7E57_9876_5432);
    let cfg = AssignPricingConfig::default();
    let mut found_count = 0usize;

    for idx in 0..16usize {
        let prob = build_assign_mip(&mut rng, idx);
        let model_opt = detect_assignment_structure(&prob);
        assert!(model_opt.is_some());
        if let Some(model) = model_opt {
            assert_eq!(model.coverage, ModelCoverage::Complete);
            let _sess = WorkSession::new(None);
            let cg = run_cg_default(&model, &cfg, 42 + idx as u64);
            if let (Some(lb_q), Some(pi), Some(rc_stars)) = (
                cg.best_lb_q,
                cg.best_pi.as_deref(),
                cg.best_rc_stars.as_deref(),
            ) && let ZeroLossSelection::Ready { pools, .. } = select_zero_loss_patterns(
                &model,
                cg.pool.patterns_by_type(),
                CertifiedSnapshot { lb_q, pi, rc_stars },
            ) && let ZeroLossSearchResult::Found(sol) = search_zero_loss_compressed(
                &model,
                &pools,
                pi,
                ZeroLossSearchCfg::default(),
                Budget::unbounded(),
            ) {
                found_count += 1;
                let red = reconstruct_reduced_solution_refs(&model, &pools, &sol);
                assert!(red.is_some());
                if let Some(rv) = red {
                    let v = verify_original_solution(&prob, &rv);
                    assert!(v.is_some_and(|x| (x - lb_q.to_f64_down()).abs() < 1e-6));
                }
            }
        }

        let mut off = SolverToggles::default();
        off.disable(Component::AssignmentPricing);
        let mut ref_cfg = SolveConfig {
            deterministic: true,
            seed: 42 + idx as u64,
            toggles: off,
            ..SolveConfig::default()
        };
        let r_out = solve_mip(&prob, &ref_cfg);
        assert_eq!(r_out.stats.status, SolveStatus::Optimal);
        ref_cfg.toggles = SolverToggles::default();
        ref_cfg.debug_solution = r_out
            .solution
            .as_ref()
            .map(|s| DebugSolution::new(s.values.clone(), 1e-6));
        let a_out = solve_mip(&prob, &ref_cfg);
        assert_eq!(a_out.stats.status, SolveStatus::Optimal);
        let (pr, pa) = (
            r_out.stats.primal_bound.unwrap_or(f64::NAN),
            a_out.stats.primal_bound.unwrap_or(f64::NAN),
        );
        assert!((pr - pa).abs() < 1e-6, "case {idx}: ref={pr} ap={pa}");
    }
    assert!(found_count >= 1, "expected >=1 lifted zero-loss cover");
}

fn build_hard_search_case() -> (AssignmentModel, Vec<Vec<PricedPattern>>, Vec<Rat128>) {
    let n_jobs = 20usize;
    let pi = vec![rat(1, 1); n_jobs];
    let model = synthetic_model(&vec![JobSense::Eq; n_jobs], &[2, 2, 2, 2, 2], Rat128::ZERO);
    let mut rng = Rng(0xDEAD_BEEF_CAFE_0001);
    let mut pools: Vec<Vec<PricedPattern>> = vec![Vec::new(); 5];
    for pool in &mut pools {
        let mut seen = BTreeSet::new();
        let mut add = |mut jobs: Vec<usize>| {
            jobs.sort_unstable();
            jobs.dedup();
            if seen.insert(jobs.clone()) {
                pool.push(zero_loss_pat(jobs, &pi, Rat128::ZERO));
            }
        };
        for _ in 0..50 {
            let sz = 1 + rng.range(3);
            add((0..sz).map(|_| rng.range(12)).collect());
        }
        for j in 12..n_jobs {
            for b in 0..4 {
                let jobs = if rng.range(2) == 0 {
                    vec![b, j, 4 + rng.range(8)]
                } else {
                    vec![b, j]
                };
                add(jobs);
            }
        }
    }
    (model, pools, pi)
}

#[test]
fn strict_zero_overshoot_under_tight_work_caps_visits_size_and_interrupt() {
    let _lock = INT_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    clear_interrupt();
    let _reset = IntReset;
    let (model, pools, pi) = build_hard_search_case();
    let refs: Vec<Vec<&PricedPattern>> = pools.iter().map(|p| p.iter().collect()).collect();
    let inconc = ZeroLossSearchResult::Inconclusive;
    let run = |work_cap: u64, max_visits: usize, b: Budget| {
        let cfg = ZeroLossSearchCfg {
            work_cap,
            max_visits,
        };
        search_zero_loss_compressed(&model, &refs, &pi, cfg, b)
    };
    for cap in [1u64, 2, 7, 17, 31, 32, 33, 64, 150, 500, 1_500] {
        let _sess = WorkSession::new(None);
        let before = work::current();
        assert_eq!(run(cap, 50_000, Budget::unbounded()), inconc);
        let used = work::current() - before;
        assert!(used > 0 && used <= cap, "overshoot: cap={cap}, used={used}");
    }
    for delta in [1u64, 15, 32, 99, 400] {
        let (start, lim) = (1_234u64, 1_234 + delta);
        let _sess = WorkSession::new(Some(lim));
        work::add(start);
        let b = Budget::deterministic(None, None).with_work_limit(Some(lim));
        assert_eq!(run(100_000, 50_000, b), inconc);
        assert!(work::current() <= lim && work::current() > start);
    }
    {
        let _sess = WorkSession::new(None);
        assert_eq!(run(1_000_000, 1, Budget::unbounded()), inconc);
        assert!(work::current() > 0 && work::current() < 5_000);
    }
    {
        let big_n = MAX_COMPRESSED_JOBS + 1;
        let big = synthetic_model(&vec![JobSense::Eq; big_n], &[1], Rat128::ZERO);
        let big_pi = vec![Rat128::ZERO; big_n];
        let _sess = WorkSession::new(None);
        let r = search_zero_loss_compressed(
            &big,
            &[Vec::new()],
            &big_pi,
            ZeroLossSearchCfg::default(),
            Budget::unbounded(),
        );
        assert_eq!((r, work::current()), (inconc.clone(), 0));
    }
    {
        let _sess = WorkSession::new(None);
        request_interrupt();
        let r = run(6_000_000, 50_000, Budget::unbounded());
        clear_interrupt();
        assert_eq!((r, work::current()), (inconc, 0));
    }
}

#[test]
fn step5_tight_budget_stops_inside_compressed_search_without_overshoot_or_step6() {
    let _g = int_read();
    let mut rng = Rng(0x2026_1231_0000_0007);
    let cfg = AssignPricingConfig::default();
    let mut selected: Option<(MipProblem, u64)> = None;
    for idx in 0..20usize {
        let prob = build_assign_mip(&mut rng, idx);
        let _sess = WorkSession::new(None);
        if let Some(m) = detect_assignment_structure(&prob) {
            let cg = run_cg_default(&m, &cfg, 42);
            if let (Some(lb_q), Some(pi), Some(rc_stars)) = (
                cg.best_lb_q,
                cg.best_pi.as_deref(),
                cg.best_rc_stars.as_deref(),
            ) && matches!(
                select_zero_loss_patterns(
                    &m,
                    cg.pool.patterns_by_type(),
                    CertifiedSnapshot { lb_q, pi, rc_stars }
                ),
                ZeroLossSelection::Ready { .. }
            ) {
                selected = Some((prob, work::current()));
                break;
            }
        }
    }
    assert!(selected.is_some(), "expected a Ready zero-loss instance");
    let Some((prob, pre_search_work)) = selected else {
        return;
    };
    let lim = pre_search_work + 10;
    let _sess = WorkSession::new(Some(lim));
    let budget = Budget::deterministic(None, None).with_work_limit(Some(lim));
    let rep = run_assignment_pricing_standalone(&prob, None, &cfg, budget, 42);
    assert!(rep.is_some() && budget.is_stopped());
    assert!(work::current() > pre_search_work && work::current() <= lim);
    assert_eq!(
        rep.map(|r| r.stage),
        Some(AssignPricingStage::HandedOffToSearch)
    );
}
