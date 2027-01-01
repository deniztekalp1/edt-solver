//! Controlled experimental ablation for Round 2 Follow-up 2 (`Component::RinsSubmip`).
//!
//! Run with:
//! `cargo test --profile dev-opt -p edt-solver-cli --test rins_two_round_ablation -- --ignored --nocapture`

use edt_solver_core::search::rins_two_round::{RinsTwoRoundConfig, RinsTwoRoundPolicy};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::TraceEvent;
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_mps::read_mps_file;
use edt_solver_verify::{CheckTolerances, check_solution};
use std::path::PathBuf;

const WORK_LIMIT: u64 = 200_000_000;
const SEED: u64 = 42;
const INSTANCES: &[&str] = &[
    "neos-1171448",
    "neos-1171737",
    "glass-sc",
    "neos-3381206-awhea",
];

struct Variant {
    name: &'static str,
    enabled: bool,
    cfg: RinsTwoRoundConfig,
}

fn all_variants() -> Vec<Variant> {
    let base = RinsTwoRoundConfig {
        policy: RinsTwoRoundPolicy::DisagreementOnly,
        disagreement_tol: 1e-4,
        use_pre_cut_lp: false,
        retry_on_miss: false,
        round_work_cap: 20_000_000,
        max_nodes: 80,
        max_free_frac_pct: 80,
    };
    vec![
        Variant {
            name: "A_base",
            enabled: false,
            cfg: base,
        },
        Variant {
            name: "B_post_1e4",
            enabled: true,
            cfg: base,
        },
        Variant {
            name: "B_pre_1e4",
            enabled: true,
            cfg: RinsTwoRoundConfig {
                use_pre_cut_lp: true,
                ..base
            },
        },
        Variant {
            name: "B_post_1e6",
            enabled: true,
            cfg: RinsTwoRoundConfig {
                disagreement_tol: 1e-6,
                ..base
            },
        },
        Variant {
            name: "C_sup_post",
            enabled: true,
            cfg: RinsTwoRoundConfig {
                policy: RinsTwoRoundPolicy::DisagreementSupport,
                ..base
            },
        },
        Variant {
            name: "C_5pct_post_imp",
            enabled: true,
            cfg: RinsTwoRoundConfig {
                policy: RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct: 5 },
                ..base
            },
        },
        Variant {
            name: "C_5pct_post_miss",
            enabled: true,
            cfg: RinsTwoRoundConfig {
                policy: RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct: 5 },
                retry_on_miss: true,
                ..base
            },
        },
        Variant {
            name: "C_5pct_pre_imp",
            enabled: true,
            cfg: RinsTwoRoundConfig {
                policy: RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct: 5 },
                use_pre_cut_lp: true,
                ..base
            },
        },
    ]
}

fn instance_path(name: &str, order: u32) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let src = root
        .join("benchmarks")
        .join("cache")
        .join("instances")
        .join(format!("{name}.mps.gz"));
    if order == 0 {
        return src;
    }
    let out_dir = std::env::temp_dir().join("edt_rins_two_round_perm");
    let dst = out_dir.join(format!("{name}.order{order}.mps"));
    if !dst.exists() {
        let bench_dir = root.join("benchmarks");
        let py = format!(
            "import sys; from pathlib import Path; sys.path.insert(0, {:?}); import mps_permute; mps_permute.materialize_permuted_mps(Path({:?}), {}, Path({:?}))",
            bench_dir.to_string_lossy(),
            src.to_string_lossy(),
            order,
            out_dir.to_string_lossy(),
        );
        let status = std::process::Command::new("python3")
            .args(["-c", &py])
            .status();
        assert!(
            status.as_ref().is_ok_and(std::process::ExitStatus::success),
            "failed to materialize permuted MPS for {name} order {order}: {status:?}"
        );
    }
    dst
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "NONE".to_string(), |x| format!("{x:.6}"))
}

fn last_inc_source(trace: &[TraceEvent]) -> String {
    trace
        .iter()
        .rev()
        .find_map(|ev| {
            if let TraceEvent::Incumbent { source, .. } = ev {
                source.clone()
            } else {
                None
            }
        })
        .unwrap_or_else(|| "-".to_string())
}

fn run_one_variant(
    var: &Variant,
    inst: &str,
    order: u32,
    prob: &edt_solver_core::problem::MipProblem,
) {
    let mut toggles = SolverToggles::default();
    if var.enabled {
        toggles.set_rins_two_round_config(var.cfg);
    } else {
        toggles.disable(Component::RinsSubmip);
    }
    let cfg = SolveConfig {
        time_limit_s: 600.0,
        threads: 1,
        seed: SEED,
        deterministic: true,
        work_limit: Some(WORK_LIMIT),
        toggles,
        ..SolveConfig::default()
    };
    let out = solve_mip(prob, &cfg);
    let chk = if let Some(sol) = out.solution.as_ref() {
        let rep = check_solution(
            prob,
            &sol.values,
            Some(sol.obj_value),
            CheckTolerances::default(),
        );
        assert!(
            rep.passed,
            "CHECKER FAIL on {} inst={} ord={}: {:?}",
            var.name, inst, order, rep.failures
        );
        "PASS"
    } else {
        "NOSOL"
    };
    let diags_str: Vec<String> = out
        .stats
        .telemetry
        .rins_two_round
        .iter()
        .map(|d| {
            format!(
                "[r{} {} skip={} int={}/{}/{} cmp={}x{}/{} w={:.2}M->{:.2}M inc={}->{}]",
                d.round,
                d.lp_source,
                d.skip_reason.as_deref().unwrap_or("ok"),
                d.total_ints,
                d.fixed_ints,
                d.free_ints,
                d.compact_vars,
                d.compact_rows,
                d.compact_nnz,
                (d.work_before as f64) / 1e6,
                (d.work_used as f64) / 1e6,
                fmt_opt(d.inc_before),
                fmt_opt(d.accepted_obj),
            )
        })
        .collect();
    println!(
        "{:<17} {:<20} {:>3} {:<10} {:>12} {:>12} {:>8} {:>10.2} {:>6} {:>7.2} {:<24} {:<6} {}",
        var.name,
        inst,
        order,
        format!("{:?}", out.stats.status),
        fmt_opt(out.stats.primal_bound),
        fmt_opt(out.stats.dual_bound),
        out.stats
            .gap_pct
            .map_or_else(|| "-".to_string(), |g| format!("{g:.2}%")),
        (out.stats.work_units as f64) / 1e6,
        out.stats.nodes,
        out.stats.wall_time_s,
        last_inc_source(&out.trace),
        chk,
        diags_str.join(" "),
    );
}

fn run_matrix(variants: &[Variant], orders: &[u32]) {
    println!(
        "{:<17} {:<20} {:>3} {:<10} {:>12} {:>12} {:>8} {:>10} {:>6} {:>7} {:<24} {:<6} DIAGS",
        "VARIANT",
        "INSTANCE",
        "ORD",
        "STATUS",
        "PRIMAL",
        "DUAL",
        "GAP%",
        "WORK_M",
        "NODES",
        "WALL_S",
        "BEST_SRC",
        "CHK",
    );
    for &inst in INSTANCES {
        for &order in orders {
            let path = instance_path(inst, order);
            let parsed = read_mps_file(&path);
            assert!(
                parsed.is_ok(),
                "failed to read {}: {parsed:?}",
                path.display()
            );
            let Ok(prob) = parsed else {
                return;
            };
            for var in variants {
                run_one_variant(var, inst, order, &prob);
            }
        }
    }
}

#[test]
#[ignore = "controlled benchmark ablation over MIPLIB instances"]
fn ablation_order0() {
    run_matrix(&all_variants(), &[0]);
}

#[test]
#[ignore = "controlled benchmark ablation over MIPLIB instances across orders 0, 1, 2"]
fn ablation_orders012() {
    run_matrix(&all_variants(), &[0, 1, 2]);
}

#[test]
#[ignore = "controlled benchmark ablation over top 6 surviving variants across orders 1 and 2"]
fn ablation_orders12_top6() {
    let keep = [
        "A_base",
        "B_post_1e4",
        "B_pre_1e4",
        "B_post_1e6",
        "C_sup_post",
        "C_5pct_post_imp",
    ];
    let vars: Vec<Variant> = all_variants()
        .into_iter()
        .filter(|v| keep.contains(&v.name))
        .collect();
    run_matrix(&vars, &[1, 2]);
}
