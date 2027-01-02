#!/usr/bin/env python3
"""Unit tests for Modal runner assembly and deep profile analyzer (no Modal network required)."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import ablate  # noqa: E402
import analyze_profile  # noqa: E402
import bench  # noqa: E402
import gate  # noqa: E402
import modal_run  # noqa: E402


class TestModalRunHelpers(unittest.TestCase):
    def test_parse_solver_list_valid_and_invalid(self) -> None:
        self.assertEqual(
            modal_run.parse_solver_list("edt-solver, highs, scip"),
            ["edt-solver", "highs", "scip"],
        )
        with self.assertRaises(ValueError):
            modal_run.parse_solver_list("")
        with self.assertRaises(ValueError):
            modal_run.parse_solver_list("edt-solver,cbc")

    def test_parse_arms_disable_valid_and_invalid(self) -> None:
        self.assertEqual(
            modal_run.parse_arms_disable(
                "default=,no_agg=row_aggregation+row_aggregation_optional,no_pack=packing_heur"
            ),
            [
                {"label": "default", "disable": ""},
                {"label": "no_agg", "disable": "row_aggregation,row_aggregation_optional"},
                {"label": "no_pack", "disable": "packing_heur"},
            ],
        )
        with self.assertRaises(ValueError):
            modal_run.parse_arms_disable("missing_eq")
        with self.assertRaises(ValueError):
            modal_run.parse_arms_disable("a=,a=packing_heur")
        with self.assertRaises(ValueError):
            modal_run.parse_arms_disable("bad=-row_aggregation")
        with self.assertRaises(ValueError):
            modal_run.parse_arms_disable("   ")

    def test_resolve_instance_filenames_custom_and_capped(self) -> None:
        names = modal_run.resolve_instance_filenames(
            tier=2,
            instances_arg="air05, bell5.mps.gz",
            max_instances=1,
        )
        self.assertEqual(names, ["air05.mps.gz"])
        t2 = modal_run.resolve_instance_filenames(tier=2)
        self.assertEqual(len(t2), 240)
        dev24 = modal_run.resolve_instance_filenames(tier=2, panel="dev24")
        self.assertEqual(len(dev24), 24)
        stage3_36 = modal_run.resolve_instance_filenames(tier=2, panel="stage3_36")
        self.assertEqual(len(stage3_36), 36)
        self.assertEqual(len(set(stage3_36)), 36)
        self.assertTrue(set(stage3_36).issubset(set(t2)))

    def test_source_hash_and_tarball_deterministic(self) -> None:
        h1 = modal_run.compute_source_hash()
        h2 = modal_run.compute_source_hash()
        self.assertEqual(h1, h2)
        t1 = modal_run.pack_rust_source_tarball()
        t2 = modal_run.pack_rust_source_tarball()
        self.assertEqual(t1, t2)
        self.assertGreater(len(t1), 1024)

    def test_assemble_local_bundle_and_analyze_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            run_id = "modal_test_300s"
            raw_dir = base / f"{run_id}_raw"
            artifacts_dir = base / f"{run_id}_artifacts"
            out_dir = base

            edt_art_dir = artifacts_dir / "edt-solver"
            edt_art_dir.mkdir(parents=True)
            (edt_art_dir / "inst_a.json").write_text(
                json.dumps(
                    {
                        "status": "OPTIMAL",
                        "telemetry": {
                            "profiler": {
                                "presolve": {"calls": 1, "time_s": 0.4, "work_units": 100},
                                "node_lp": {"calls": 10, "time_s": 1.6, "work_units": 900},
                            },
                            "cuts_by_family": {
                                "GMI": {"generated": 12, "applied": 4, "time_s": 0.2, "bound_gain": 1.5}
                            },
                            "heuristics": {
                                "FeasibilityJump": {"calls": 1, "feasible": 1, "improved": 1, "time_s": 0.1}
                            },
                            "presolve_passes": {
                                "singleton": {"calls": 2, "bounds_tightened": 5, "rows_removed": 3, "time_s": 0.05}
                            },
                            "lp": {"solves": 12, "warm_starts": 10, "refactorizations": 2, "solve_time_s": 1.4},
                            "search": {"strong_branch_calls": 3, "strong_branch_time_s": 0.3},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (edt_art_dir / "inst_b.json").write_text(
                json.dumps(
                    {
                        "status": "TIME_LIMIT",
                        "telemetry": {
                            "profiler": {
                                "root_lp_simplex": {"calls": 1, "time_s": 250.0, "work_units": 50000},
                                "presolve": {"calls": 1, "time_s": 5.0, "work_units": 200},
                            },
                            "lp": {"solves": 1, "refactorizations": 25, "solve_time_s": 250.0},
                            "search": {},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with gzip.open(edt_art_dir / "inst_b.trace.jsonl.gz", "wt", encoding="utf-8") as gz_f:
                gz_f.write(
                    "\n".join(
                        [
                            json.dumps({"elapsed_s": 30.0, "event": "heartbeat", "primal_bound": 120.0, "dual_bound": 80.0}),
                            json.dumps({"elapsed_s": 240.0, "event": "heartbeat", "primal_bound": 120.0, "dual_bound": 80.0}),
                            json.dumps({"elapsed_s": 300.0, "event": "finish", "primal_bound": 120.0, "dual_bound": 80.0}),
                        ]
                    )
                    + "\n"
                )

            records = [
                bench.RunResult(
                    instance="inst_a",
                    solver="edt-solver",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=5,
                    wall_time_s=2.0,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    presolve_s=0.4,
                    search_s=1.6,
                    cpu_time_s=1.95,
                    peak_rss_mb=42.0,
                    raw_json_path=f"/results/{run_id}/artifacts/edt-solver/inst_a.json",
                ),
                bench.RunResult(
                    instance="inst_a",
                    solver="highs",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=1,
                    wall_time_s=0.5,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    cpu_time_s=0.48,
                    peak_rss_mb=30.0,
                ),
                bench.RunResult(
                    instance="inst_b",
                    solver="edt-solver",
                    status="TIME_LIMIT",
                    primal=120.0,
                    dual=80.0,
                    gap_pct=33.33,
                    nodes=0,
                    wall_time_s=300.0,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    root_lp_s=250.0,
                    presolve_s=5.0,
                    cpu_time_s=299.0,
                    peak_rss_mb=512.0,
                    raw_json_path=f"/results/{run_id}/artifacts/edt-solver/inst_b.json",
                    raw_trace_path=f"/results/{run_id}/artifacts/edt-solver/inst_b.trace.jsonl.gz",
                ),
                bench.RunResult(
                    instance="inst_b",
                    solver="highs",
                    status="OPTIMAL",
                    primal=100.0,
                    dual=100.0,
                    gap_pct=0.0,
                    nodes=12,
                    wall_time_s=3.2,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    cpu_time_s=3.1,
                    peak_rss_mb=88.0,
                ),
            ]
            for r in records:
                p = raw_dir / r.instance / f"{r.solver}.result.json"
                modal_run.atomic_write_json(
                    p,
                    {
                        "result": asdict(r),
                        "host": {"cpu_model": "Test Xeon", "solver_version": f"{r.solver} 1.0"},
                    },
                )

            bundle = modal_run.assemble_local_bundle(
                run_id=run_id,
                raw_dir=raw_dir,
                artifacts_dir=artifacts_dir,
                output_dir=out_dir,
                expected_instances=["inst_a.mps.gz", "inst_b.mps.gz"],
                expected_solvers=["edt-solver", "highs"],
                time_limit=300.0,
                seed=42,
                tier=2,
                root=base,
            )
            self.assertEqual(bundle["total_results"], 4)
            self.assertEqual(bundle["missing_pairs"], [])
            self.assertEqual(bundle["summary"]["edt-solver"]["solved"], 1)
            self.assertEqual(bundle["summary"]["highs"]["solved"], 2)

            summary = analyze_profile.analyze_run(Path(bundle["csv_path"]), artifacts_dir=artifacts_dir)
            self.assertEqual(summary["raw_telemetry_coverage"]["raw_json_loaded"], 2)
            self.assertEqual(summary["raw_telemetry_coverage"]["raw_trace_loaded"], 1)
            self.assertEqual(summary["bottlenecks_rival_solved"].get("root_lp_bound"), 1)
            self.assertEqual(summary["raw_telemetry_coverage"]["unsolved_flatlined_last_60s"], 1)
            md = analyze_profile.render_markdown_report(summary)
            self.assertIn("Headline Mittelmann comparison", md)
            self.assertIn("root_lp_bound", md)

    def test_classifier_handles_iteration_limit_and_signed_root_bound(self) -> None:
        edt_iter = bench.RunResult(
            instance="dano3_3",
            solver="edt-solver",
            status="ITERATION_LIMIT",
            primal=None,
            dual=576.0,
            gap_pct=None,
            nodes=2,
            wall_time_s=40.7,
            check_ok=True,
            solchecker_ok=None,
            solu_ok=True,
            errors=[],
            root_lp_s=35.0,
        )
        self.assertEqual(
            analyze_profile.classify_unsolved_bottleneck(edt_iter, None, {}, {}),
            "iteration_limit_abort",
        )

        edt_stronger_root = bench.RunResult(
            instance="neos-787933",
            solver="edt-solver",
            status="TIME_LIMIT",
            primal=30.0,
            dual=10.0,
            gap_pct=66.7,
            nodes=5000,
            wall_time_s=300.0,
            check_ok=True,
            solchecker_ok=True,
            solu_ok=True,
            errors=[],
            search_s=285.0,
            root_bound_after_cuts=15.0,
            sense="min",
        )
        highs_weaker_root = bench.RunResult(
            instance="neos-787933",
            solver="highs",
            status="OPTIMAL",
            primal=30.0,
            dual=30.0,
            gap_pct=0.0,
            nodes=10,
            wall_time_s=20.0,
            check_ok=True,
            solchecker_ok=True,
            solu_ok=True,
            errors=[],
            root_bound_after_cuts=10.0,
            sense="min",
        )
        self.assertEqual(
            analyze_profile.classify_unsolved_bottleneck(
                edt_stronger_root, None, {"still_improving_last_60s": True}, {"highs": highs_weaker_root}
            ),
            "tree_search_progressing",
        )
        self.assertEqual(
            analyze_profile.classify_unsolved_bottleneck(
                edt_stronger_root, None, {"still_improving_last_60s": False}, {"highs": highs_weaker_root}
            ),
            "tree_search_stalled",
        )
        self.assertEqual(
            analyze_profile.classify_unsolved_bottleneck(
                edt_stronger_root, None, {}, {}, solu_entry=bench.SoluEntry("inf", None)
            ),
            "infeasible_unproven",
        )
        self.assertEqual(
            analyze_profile.classify_reference_state(edt_stronger_root, bench.SoluEntry("opt", 30.0)),
            "found_opt_need_dual",
        )
        self.assertEqual(
            analyze_profile.classify_reference_state(edt_stronger_root, bench.SoluEntry("opt", 10.0)),
            "dual_at_opt_need_primal",
        )
        highs_stronger_root = bench.RunResult(
            instance="neos-787933",
            solver="highs",
            status="OPTIMAL",
            primal=30.0,
            dual=30.0,
            gap_pct=0.0,
            nodes=10,
            wall_time_s=20.0,
            check_ok=True,
            solchecker_ok=True,
            solu_ok=True,
            errors=[],
            root_bound_after_cuts=25.0,
            sense="min",
        )
        self.assertEqual(
            analyze_profile.classify_unsolved_bottleneck(
                edt_stronger_root, None, {}, {"highs": highs_stronger_root}
            ),
            "weak_root_dual_bound",
        )

    def test_deletion_guard_blocks_sole_proof_loss_and_passes_safe_removal(self) -> None:
        base_rows = [
            {"instance": "neos859080", "status": "INFEASIBLE", "failed": False},
            {"instance": "air05", "status": "OPTIMAL", "failed": False},
            {"instance": "hard1", "status": "TIME_LIMIT", "failed": False},
        ]
        lost_rows = [
            {"instance": "neos859080", "status": "TIME_LIMIT", "failed": False},
            {"instance": "air05", "status": "OPTIMAL", "failed": False},
            {"instance": "hard1", "status": "OPTIMAL", "failed": False},
        ]
        rep_block = ablate.evaluate_deletion_guard(base_rows, lost_rows)
        self.assertTrue(rep_block["blocked"])
        self.assertEqual(rep_block["solved_to_unsolved"], ["neos859080"])
        self.assertEqual(rep_block["unsolved_to_solved"], ["hard1"])

        safe_rows = [
            {"instance": "neos859080", "status": "INFEASIBLE", "failed": False},
            {"instance": "air05", "status": "OPTIMAL", "failed": False},
            {"instance": "hard1", "status": "TIME_LIMIT", "failed": False},
        ]
        rep_pass = ablate.evaluate_deletion_guard(base_rows, safe_rows)
        self.assertFalse(rep_pass["blocked"])
        self.assertEqual(rep_pass["solved_to_unsolved"], [])

    def test_stage3_ab_evaluator_reports_metrics_transitions_and_root_gap_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td)
            solu_file = base_dir / "test.solu"
            solu_file.write_text("=opt= m_easy 100.0\n=opt= m_hard 100.0\n=opt= m_gain 50.0\n", encoding="utf-8")
            csv_file = base_dir / "ab.csv"
            csv_file.write_text(
                "\n".join(
                    [
                        "instance,solver,status,gap_pct,wall_time_s,primal_dual_integral,check_ok,solchecker_ok,solu_ok,errors,root_lp_bound,root_bound_after_cuts",
                        "m_easy,base,OPTIMAL,0.0,2.0,0.5,True,True,True,,80.0,90.0",
                        "m_easy,cand,TIME_LIMIT,5.0,60.0,3.0,True,True,True,,80.0,95.0",
                        "m_hard,base,TIME_LIMIT,20.0,60.0,10.0,True,True,True,,60.0,60.0",
                        "m_hard,cand,TIME_LIMIT,10.0,60.0,6.0,True,True,True,,60.0,80.0",
                        "m_gain,base,TIME_LIMIT,8.0,60.0,5.0,True,True,True,,30.0,30.0",
                        "m_gain,cand,OPTIMAL,0.0,15.0,1.0,True,True,True,,30.0,50.0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep = gate.evaluate_stage3_ab(csv_file, time_limit=60.0, solu_path=solu_file)
            self.assertEqual(rep["n"], 3)
            self.assertEqual(rep["base"]["solved"], 1)
            self.assertEqual(rep["cand"]["solved"], 1)
            self.assertEqual(rep["solved_to_unsolved"], ["m_easy"])
            self.assertEqual(rep["unsolved_to_solved"], ["m_gain"])
            self.assertEqual(rep["common_unsolved_with_gap"], 1)
            self.assertAlmostEqual(rep["base"]["mean_common_unsolved_gap_pct"], 20.0)
            self.assertAlmostEqual(rep["cand"]["mean_common_unsolved_gap_pct"], 10.0)
            self.assertEqual(rep["base"]["root_gap_closed_zeros"], 2)
            self.assertEqual(rep["cand"]["root_gap_closed_zeros"], 0)
            self.assertAlmostEqual(rep["cand"]["root_gap_closed_median"], 0.75)

    def test_popso_adapter_parsing_and_modal_support(self) -> None:
        self.assertEqual(
            modal_run.parse_solver_list("edt-solver, popso"),
            ["edt-solver", "popso"],
        )
        anchor60 = modal_run.resolve_instance_filenames(tier=2, panel="anchor_60")
        self.assertEqual(len(anchor60), 60)
        self.assertEqual(len(set(anchor60)), 60)
        self.assertEqual(bench.parse_popso_status("INF_OR_UNBD"), "INFEASIBLE_OR_UNBOUNDED")
        self.assertEqual(bench.parse_popso_status("TIME_LIMIT"), "TIME_LIMIT")
        sample_log = (
            "Model demo: 4 rows, 18 columns (18 integer), 72 nonzeros, read in 0.012s\n"
            "ROOTSTAT bound=11.0 lp=11.5 nodelp=11.0 rounds=2 cuts=5 rows=3 time=0.045\n"
            "Root time: 0.04s: first LP 0.01, cut separation 0.01, cut re-solves 0.01, "
            "rest of the cut loops 0.00, heuristics 0.01, strong branching 0.00, symmetry 0.00, other 0.00\n"
            "Status: OPTIMAL\nObjective: 11\nBound: 11\nNodes: 3\nLP iterations: 42\nWork: 1234\nTime: 0.050s (total 0.062s)\n"
        )
        parsed = bench.parse_popso_log(sample_log)
        self.assertAlmostEqual(parsed["parse_s"], 0.012)
        self.assertAlmostEqual(parsed["root_lp_bound"], 11.5)
        self.assertAlmostEqual(parsed["root_bound_after_cuts"], 11.0)
        self.assertEqual(parsed["cuts_applied"], 5)
        self.assertAlmostEqual(parsed["cuts_s"], 0.02)
        self.assertEqual(parsed["work_units"], 1234)
        self.assertEqual(parsed["nodes"], 3)

        with tempfile.TemporaryDirectory() as td:
            raw_sol = Path(td) / "raw.sol"
            raw_sol.write_text("# Solution\n# Status = OPTIMAL\nx0 0\nx1 2.5\n", encoding="utf-8")
            vals = bench.parse_popso_sol_file(raw_sol)
            self.assertEqual(vals, {"x0": 0.0, "x1": 2.5})

    def test_analyze_profile_popso_peer_comparison_and_tail_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            run_id = "modal_popso_30s"
            artifacts_dir = base / f"{run_id}_artifacts"
            (artifacts_dir / "edt-solver").mkdir(parents=True)
            (artifacts_dir / "popso").mkdir(parents=True)

            (artifacts_dir / "edt-solver" / "inst_x.json").write_text(
                json.dumps(
                    {
                        "status": "TIME_LIMIT",
                        "telemetry": {
                            "cut_pool": {"pool_inserted": 50, "pool_reentered": 10, "lp_retired_to_pool": 12},
                            "lp_epochs": {"epoch_transitions": 3, "basis_remap_success": 2, "tree_lp_cuts_purged": 5},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (artifacts_dir / "edt-solver" / "inst_x.trace.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"event": "root_bound", "dual_bound": 80.0, "elapsed_s": 1.0}),
                        json.dumps({"event": "incumbent", "node": 0, "primal_bound": 120.0, "elapsed_s": 5.0, "source": "feaspump"}),
                        json.dumps({"event": "incumbent", "node": 10, "primal_bound": 105.0, "elapsed_s": 28.0, "source": "rens"}),
                        json.dumps({"event": "finish", "status": "TIME_LIMIT", "primal_bound": 105.0, "dual_bound": 85.0, "elapsed_s": 30.0}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (artifacts_dir / "popso" / "inst_x.json").write_text(
                json.dumps(
                    {
                        "model": {"row_classes": {"set_covering": 120, "knapsack": 5}},
                        "run": {
                            "status": "OPTIMAL",
                            "barrier_iterations": 25,
                            "restarts": 1,
                            "incumbents": [{"time": 0.4, "objective": 100.0, "source": "conflict search", "count": 1}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            csv_path = base / f"{run_id}.csv"
            rows = [
                bench.RunResult(
                    instance="inst_x",
                    solver="edt-solver",
                    status="TIME_LIMIT",
                    primal=105.0,
                    dual=85.0,
                    gap_pct=19.05,
                    nodes=100,
                    wall_time_s=30.0,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    orig_nnz=1000,
                    presolved_nnz=900,
                    time_to_first_feasible_s=5.0,
                ),
                bench.RunResult(
                    instance="inst_x",
                    solver="popso",
                    status="OPTIMAL",
                    primal=100.0,
                    dual=100.0,
                    gap_pct=0.0,
                    nodes=10,
                    wall_time_s=4.2,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    orig_nnz=1000,
                    presolved_nnz=500,
                    time_to_first_feasible_s=0.4,
                ),
            ]
            bench.write_results_csv_atomic(csv_path, rows)
            bench.write_run_metadata_atomic(
                csv_path,
                {"run_id": run_id, "time_limit_s": 30.0, "solver_versions": {"edt-solver": "0.1.0", "popso": "popso 0.17.7"}},
            )
            summary = analyze_profile.analyze_run(csv_path, artifacts_dir=artifacts_dir)
            self.assertEqual(summary["overlap"]["popso_only_vs_edt"], 1)
            self.assertEqual(summary["overlap"]["either_rival_not_edt"], 1)
            self.assertEqual(summary["raw_telemetry_coverage"]["unsolved_still_improving_last_60s"], 1)
            self.assertEqual(summary["cut_pool_telemetry"]["pool_inserted"], 50.0)
            self.assertEqual(summary["lp_epochs_telemetry"]["epoch_transitions"], 3.0)
            self.assertEqual(summary["edt_incumbent_first_sources"], {"feaspump": 1})
            pc = summary["peer_comparisons"]["popso"]
            self.assertEqual(pc["popso_barrier_used_count"], 1)
            self.assertEqual(pc["popso_incumbent_first_sources"], {"conflict search": 1})
            self.assertIn("set_covering", summary["structure_breakdown"])
            md = analyze_profile.render_markdown_report(summary)
            self.assertIn("Head-to-head stage comparison", md)
            self.assertIn("popso (s)", md)
            self.assertIn("Cut pool & LP epochs", md)

    def test_solver_version_check_cmd_handles_large_output_and_propagates_failures(self) -> None:
        import os
        import stat
        import subprocess

        self.assertNotIn("|| true", modal_run.SOLVER_VERSION_CHECK_CMD)
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td)
            solchecker = bin_dir / "solchecker"
            solchecker.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            solchecker.chmod(solchecker.stat().st_mode | stat.S_IXUSR)

            for name, body in {
                "highs": "#!/bin/sh\necho 'HiGHS 1.16.1'\n",
                "popso": "#!/bin/sh\necho 'popso 0.30.0'\n",
                "scip": (
                    "#!/bin/sh\n"
                    "echo 'SCIP version 10.1.0'\n"
                    "python3 -c 'print(\"x\" * 200000)'\n"
                ),
            }.items():
                p = bin_dir / name
                p.write_text(body, encoding="utf-8")
                p.chmod(p.stat().st_mode | stat.S_IXUSR)

            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["SOLCHECKER_BIN"] = str(solchecker)

            ok = subprocess.run(
                ["/bin/sh", "-c", modal_run.SOLVER_VERSION_CHECK_CMD],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)
            self.assertIn("SCIP version 10.1.0", ok.stdout)

            failing_scip = bin_dir / "scip"
            failing_scip.write_text("#!/bin/sh\necho 'missing lib' >&2\nexit 127\n", encoding="utf-8")
            failing_scip.chmod(failing_scip.stat().st_mode | stat.S_IXUSR)

            fail = subprocess.run(
                ["/bin/sh", "-c", modal_run.SOLVER_VERSION_CHECK_CMD],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(fail.returncode, 0)


if __name__ == "__main__":
    unittest.main()
