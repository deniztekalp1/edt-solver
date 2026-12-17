use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, SolveOutput, solve_mip};
use edt_solver_core::stats::SolveStatus;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn make_multinode_mip() -> MipProblem {
    let n = 50usize;
    let m = 10usize;
    let mut x = 0x5010_CAFE_BABEu64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let vars: Vec<Variable> = (0..n)
        .map(|j| Variable {
            name: format!("x{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: -(((next() % 19) + 5) as f64),
        })
        .collect();
    let mut rows = Vec::with_capacity(m);
    for i in 0..m {
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let mut total_w = 0.0_f64;
        for j in 0..n {
            if (i + j) % 2 == 0 || (next() % 3 == 0) {
                let w = ((next() % 11) + 2) as f64;
                cols.push(ColIdx(j as u32));
                vals.push(w);
                total_w += w;
            }
        }
        rows.push(ConstraintRow {
            name: format!("r{i}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: (total_w * 0.42).floor(),
            cols,
            vals,
        });
    }
    MipProblem::new(
        "det_stress_mip".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

fn assert_bit_identical(a: &SolveOutput, b: &SolveOutput, label: &str) {
    assert_eq!(a.stats.status, b.stats.status, "{label}: status mismatch");
    assert_eq!(a.stats.nodes, b.stats.nodes, "{label}: nodes mismatch");
    assert_eq!(
        a.stats.lp_iters, b.stats.lp_iters,
        "{label}: lp_iters mismatch"
    );
    assert_eq!(
        a.stats.work_units, b.stats.work_units,
        "{label}: work_units mismatch"
    );
    assert_eq!(
        a.stats.dual_bound.map(f64::to_bits),
        b.stats.dual_bound.map(f64::to_bits),
        "{label}: dual_bound mismatch ({:?} vs {:?})",
        a.stats.dual_bound,
        b.stats.dual_bound
    );
    assert_eq!(
        a.stats.primal_bound.map(f64::to_bits),
        b.stats.primal_bound.map(f64::to_bits),
        "{label}: primal_bound mismatch ({:?} vs {:?})",
        a.stats.primal_bound,
        b.stats.primal_bound
    );
}

#[test]
fn deterministic_work_limit_stops_cleanly_and_repeats_bit_identically() {
    let prob = make_multinode_mip();
    let probe_cfg = SolveConfig {
        deterministic: true,
        time_limit_s: 0.0,
        threads: 1,
        seed: 42,
        node_limit: Some(120),
        ..SolveConfig::default()
    };
    let probe = solve_mip(&prob, &probe_cfg);
    assert!(
        probe.stats.work_units > 10_000,
        "expected substantial work_units, got {}",
        probe.stats.work_units
    );

    let tight_limit = (probe.stats.work_units / 3).max(2_000);
    for threads in [1usize, 2usize, 4usize] {
        let cfg = SolveConfig {
            deterministic: true,
            time_limit_s: 0.0,
            threads,
            seed: 42,
            work_limit: Some(tight_limit),
            ..SolveConfig::default()
        };
        let r1 = solve_mip(&prob, &cfg);
        let r2 = solve_mip(&prob, &cfg);
        assert_eq!(
            r1.stats.status,
            SolveStatus::WorkLimit,
            "threads={threads} expected WorkLimit, got {:?} (work={})",
            r1.stats.status,
            r1.stats.work_units
        );
        assert!(
            r1.stats.work_units >= tight_limit,
            "threads={threads} expected work_units >= {tight_limit}, got {}",
            r1.stats.work_units
        );
        assert_bit_identical(&r1, &r2, &format!("work_limit_t{threads}"));
    }
}

#[test]
fn clock_scale_does_not_affect_deterministic_solve() {
    let prob = make_multinode_mip();
    for threads in [1usize, 2usize, 4usize] {
        let base_cfg = SolveConfig {
            deterministic: true,
            time_limit_s: 0.01,
            threads,
            seed: 42,
            node_limit: Some(160),
            clock_scale: 1.0,
            ..SolveConfig::default()
        };
        let scaled_cfg = SolveConfig {
            clock_scale: 4.0,
            ..base_cfg.clone()
        };
        let r_base = solve_mip(&prob, &base_cfg);
        let r_scaled = solve_mip(&prob, &scaled_cfg);
        assert!(
            r_base.stats.nodes >= 40,
            "expected multi-node search (threads={threads}), got {} nodes",
            r_base.stats.nodes
        );
        assert!(r_base.stats.work_units > 0);
        assert_bit_identical(&r_base, &r_scaled, &format!("clock_scale_t{threads}"));
    }
}

#[test]
fn cpu_contention_does_not_affect_deterministic_solve() {
    let prob = make_multinode_mip();
    for threads in [1usize, 2usize, 4usize] {
        let cfg = SolveConfig {
            deterministic: true,
            time_limit_s: 0.0,
            threads,
            seed: 42,
            node_limit: Some(160),
            ..SolveConfig::default()
        };
        let idle = solve_mip(&prob, &cfg);
        assert!(
            idle.stats.nodes >= 40,
            "expected multi-node search (threads={threads}), got {} nodes",
            idle.stats.nodes
        );
        assert!(idle.stats.work_units > 0);

        let stop = Arc::new(AtomicBool::new(false));
        let mut burners = Vec::with_capacity(2);
        for b in 0..2u64 {
            let flag = Arc::clone(&stop);
            burners.push(std::thread::spawn(move || {
                let mut acc = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(b);
                while !flag.load(Ordering::Relaxed) {
                    acc = acc.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    std::hint::black_box(acc);
                }
            }));
        }

        let contended = solve_mip(&prob, &cfg);
        stop.store(true, Ordering::Relaxed);
        for h in burners {
            let _ = h.join();
        }

        assert_bit_identical(&idle, &contended, &format!("cpu_contention_t{threads}"));
    }
}

#[test]
fn parallel_plunge_carry_repeats_bit_identically_on_2_and_4_threads() {
    let prob = make_multinode_mip();
    for threads in [2usize, 4usize] {
        let cfg = SolveConfig {
            deterministic: true,
            time_limit_s: 0.0,
            threads,
            seed: 42,
            node_limit: Some(250),
            ..SolveConfig::default()
        };
        let r1 = solve_mip(&prob, &cfg);
        let r2 = solve_mip(&prob, &cfg);
        assert!(
            r1.stats.nodes >= 120,
            "expected multi-round parallel plunge carry on threads={threads}, got {} nodes",
            r1.stats.nodes
        );
        assert_eq!(r1.stats.cuts_applied, r2.stats.cuts_applied);
        assert_bit_identical(&r1, &r2, &format!("plunge_carry_t{threads}"));
    }
}
