use edt_solver_core::budget::{clear_interrupt, request_interrupt};
use edt_solver_core::index::{ColIdx, NodeId};
use edt_solver_core::lp::{LpConfig, LpProblem, solve_lp};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, solve_mip, solve_mip_with_trace_sink};
use edt_solver_core::stats::{SolveStatus, TraceEvent, compute_primal_dual_integral};
use std::collections::BTreeMap;
use std::sync::RwLock;

static INTERRUPT_GATE: RwLock<()> = RwLock::new(());

fn make_branching_knapsack(
    name: &str,
    sense: ObjSense,
    n: usize,
    m: usize,
    obj_scale: f64,
    obj_offset: f64,
) -> MipProblem {
    let mut state = 0x5010_CAFE_BABEu64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let sign = match sense {
        ObjSense::Minimize => -1.0,
        ObjSense::Maximize => 1.0,
    };
    let vars: Vec<Variable> = (0..n)
        .map(|j| Variable {
            name: format!("x{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * (((next() % 19) + 5) as f64) * obj_scale,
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
            rhs: (total_w * 0.43).floor(),
            cols,
            vals,
        });
    }
    MipProblem::new(
        name.to_string(),
        "obj".to_string(),
        sense,
        obj_offset,
        vars,
        rows,
    )
}

fn pdi_base_trace(instance: &str) -> Vec<TraceEvent> {
    vec![
        TraceEvent::Start {
            instance: instance.to_string(),
            num_vars: 10,
            num_rows: 4,
            seed: 1,
        },
        TraceEvent::RootBound {
            dual_bound: 50.0,
            elapsed_s: 0.0,
            work_units: 0,
        },
        TraceEvent::Incumbent {
            node: NodeId(1),
            primal_bound: 100.0,
            elapsed_s: 0.0,
            work_units: 0,
            source: None,
        },
    ]
}

#[test]
fn dual_bound_pdi_is_strictly_smaller_than_root_only_and_integrates_partial_heartbeats() {
    let mut root_only = pdi_base_trace("pdi_test");
    root_only.push(TraceEvent::Finish {
        status: SolveStatus::TimeLimit,
        primal_bound: Some(100.0),
        dual_bound: Some(90.0),
        elapsed_s: 10.0,
        work_units: 1_000,
    });
    let mut with_tree_dual = pdi_base_trace("pdi_test");
    with_tree_dual.extend([
        TraceEvent::DualBound {
            node: 20,
            dual_bound: 90.0,
            elapsed_s: 2.0,
            work_units: 200,
        },
        TraceEvent::Finish {
            status: SolveStatus::TimeLimit,
            primal_bound: Some(100.0),
            dual_bound: Some(90.0),
            elapsed_s: 10.0,
            work_units: 1_000,
        },
    ]);

    let pdi_root = compute_primal_dual_integral(&root_only);
    let pdi_tree = compute_primal_dual_integral(&with_tree_dual);
    assert!(
        pdi_tree < pdi_root - 1.0,
        "expected DualBound PDI ({pdi_tree}) < root-only PDI ({pdi_root})"
    );
    assert!(
        (pdi_tree - 1.8).abs() < 1e-9,
        "expected exact tree PDI 1.8, got {pdi_tree}"
    );

    let mut partial_hb = pdi_base_trace("sigkill_test");
    partial_hb.extend([
        TraceEvent::Heartbeat {
            elapsed_s: 4.0,
            nodes: 50,
            lp_iters: 400,
            work_units: 10_000,
            primal_bound: Some(100.0),
            dual_bound: Some(75.0),
        },
        TraceEvent::Heartbeat {
            elapsed_s: 8.0,
            nodes: 120,
            lp_iters: 900,
            work_units: 25_000,
            primal_bound: Some(100.0),
            dual_bound: Some(75.0),
        },
    ]);
    let pdi_hb = compute_primal_dual_integral(&partial_hb);
    assert!(
        (pdi_hb - 3.0).abs() < 1e-9,
        "expected exact partial heartbeat PDI 3.0, got {pdi_hb}"
    );
}

#[test]
fn live_trace_sink_unscales_lattice_emits_monotonic_dual_bounds_and_sink_only_heartbeats() {
    let _guard = INTERRUPT_GATE.read();
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let prob = make_branching_knapsack("lattice_stream", sense, 30, 8, 200.0, 17.5);
        let cfg = SolveConfig {
            time_limit_s: 15.0,
            threads: 1,
            seed: 42,
            ..SolveConfig::default()
        };
        let mut streamed = Vec::new();
        let mut sink = |ev: &TraceEvent| streamed.push(ev.clone());
        let out = solve_mip_with_trace_sink(&prob, &cfg, Some(&mut sink), Some(1e-6));

        assert_eq!(out.stats.sense, sense);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            !out.trace
                .iter()
                .any(|e| matches!(e, TraceEvent::Heartbeat { .. })),
            "output.trace must never include Heartbeat events"
        );
        assert!(
            streamed
                .iter()
                .any(|e| matches!(e, TraceEvent::Heartbeat { .. })),
            "live sink should receive Heartbeat events with tiny interval"
        );
        let non_hb_streamed: Vec<&TraceEvent> = streamed
            .iter()
            .filter(|e| !matches!(e, TraceEvent::Heartbeat { .. }))
            .collect();
        assert_eq!(non_hb_streamed.len(), out.trace.len());

        let mut prev_dual: Option<f64> = None;
        for (live, stored) in non_hb_streamed.iter().zip(out.trace.iter()) {
            match (live, stored) {
                (
                    TraceEvent::RootBound { dual_bound: ld, .. },
                    TraceEvent::RootBound { dual_bound: sd, .. },
                )
                | (
                    TraceEvent::DualBound { dual_bound: ld, .. },
                    TraceEvent::DualBound { dual_bound: sd, .. },
                ) => {
                    assert!(
                        (ld - sd).abs() < 1e-6 * (1.0 + sd.abs()),
                        "unscaled live dual {ld} != finalized dual {sd}"
                    );
                    if let Some(p) = prev_dual {
                        match sense {
                            ObjSense::Minimize => assert!(*sd >= p - 1e-6),
                            ObjSense::Maximize => assert!(*sd <= p + 1e-6),
                        }
                    }
                    prev_dual = Some(*sd);
                }
                (
                    TraceEvent::Incumbent {
                        primal_bound: lp,
                        source: lsrc,
                        ..
                    },
                    TraceEvent::Incumbent {
                        primal_bound: sp,
                        source: ssrc,
                        ..
                    },
                ) => {
                    assert!(
                        (lp - sp).abs() < 1e-6 * (1.0 + sp.abs()),
                        "unscaled live primal {lp} != finalized primal {sp}"
                    );
                    assert_eq!(lsrc, ssrc, "live and stored incumbent source must match");
                    assert!(
                        ssrc.as_deref().is_some_and(|s| s.contains(':')),
                        "incumbent event must carry a phase:source tag, got {ssrc:?}"
                    );
                }
                _ => {}
            }
        }
        assert!(
            out.trace
                .iter()
                .any(|e| matches!(e, TraceEvent::DualBound { .. })),
            "branching MIP should emit tree DualBound events"
        );
    }
}

#[test]
fn component_profiler_and_work_accounting_cover_hot_subsystems_serial_and_parallel() {
    let _guard = INTERRUPT_GATE.read();
    let prob = make_branching_knapsack("profiler_cov", ObjSense::Minimize, 34, 9, 1.0, 0.0);

    let lp = LpProblem::from_mip(&prob, None, None);
    let lp_sol = solve_lp(&lp, &LpConfig::default());
    assert!(lp_sol.telemetry.safe_dual_calls > 0);
    assert!(
        lp_sol.telemetry.safe_dual_work > 0,
        "safe_dual must record deterministic work units"
    );

    for threads in [1usize, 2usize] {
        let cfg = SolveConfig {
            time_limit_s: 15.0,
            threads,
            seed: 42,
            deterministic: true,
            node_limit: Some(160),
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert!(matches!(
            out.stats.status,
            SolveStatus::Optimal | SolveStatus::NodeLimit
        ));
        let prof = &out.stats.telemetry.profiler;
        for key in [
            "presolve",
            "root_setup",
            "root_lp_simplex",
            "cut_precomp",
            "cut_separation",
            "node_lp",
            "safe_dual",
            "propagation",
            "branch_and_queue",
        ] {
            let entry = prof.get(key);
            assert!(
                entry.is_some_and(|e| e.calls > 0 && e.work_units > 0),
                "threads={threads} profiler component '{key}' missing or zero work: {entry:?}"
            );
        }
        if threads > 1 && out.stats.nodes >= 40 {
            assert!(
                prof.get("parallel_merge").is_some_and(|e| e.calls > 0),
                "expected parallel_merge calls on multi-thread solve"
            );
        }
        let prof_time: f64 = prof.values().map(|c| c.time_s).sum();
        assert!(
            prof_time > 0.0,
            "profiler total time should be strictly positive"
        );
    }
}

#[test]
fn cut_bound_gain_never_exceeds_net_root_improvement() {
    let _guard = INTERRUPT_GATE.read();
    let prob = make_branching_knapsack("cut_gain_bound", ObjSense::Minimize, 26, 8, 1.0, 0.0);
    let out = solve_mip(&prob, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let tel = &out.stats.telemetry;
    if let (Some(before), Some(after)) = (
        tel.search.root_bound_before_cuts,
        tel.search.root_bound_after_cuts,
    ) {
        let final_dual = out.stats.dual_bound.unwrap_or(after);
        let net_cap = (final_dual - before).max((after - before).max(0.0));
        let sum_gain: f64 = tel.cuts_by_family.values().map(|c| c.bound_gain).sum();
        assert!(
            sum_gain <= net_cap + 1e-4 * (1.0 + net_cap.abs()),
            "sum(bound_gain)={sum_gain} exceeded net root improvement cap={net_cap} (before={before}, after={after}, dual={final_dual})"
        );
    }
}

#[test]
fn request_interrupt_stops_search_gracefully_with_interrupted_status_and_valid_dual() {
    let _guard = INTERRUPT_GATE.write();
    clear_interrupt();
    let prob = make_branching_knapsack("interrupt_test", ObjSense::Minimize, 38, 10, 1.0, 0.0);
    let cfg = SolveConfig {
        time_limit_s: 30.0,
        threads: 1,
        seed: 42,
        ..SolveConfig::default()
    };
    let mut fired = false;
    let mut sink = |ev: &TraceEvent| {
        if !fired && matches!(ev, TraceEvent::RootBound { .. }) {
            fired = true;
            request_interrupt();
        }
    };
    let out = solve_mip_with_trace_sink(&prob, &cfg, Some(&mut sink), None);
    clear_interrupt();

    assert!(fired, "expected RootBound event to trigger interrupt");
    assert_eq!(out.stats.status, SolveStatus::Interrupted);
    assert!(
        out.stats.dual_bound.is_some_and(f64::is_finite),
        "interrupted solve must preserve safe dual bound"
    );
    let prof_keys: BTreeMap<_, _> = out.stats.telemetry.profiler.clone();
    assert!(prof_keys.contains_key("presolve"));
}
