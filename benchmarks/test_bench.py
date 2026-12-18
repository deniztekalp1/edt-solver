#!/usr/bin/env python3
"""Adversarial unit tests for benchmarks/bench.py verification logic.

Ensures the benchmark harness rejects bogus, incomplete, or contradictory solver outputs
and never silently approves invalid answers.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import random
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablate  # noqa: E402
import bench  # noqa: E402
import bench_lp  # noqa: E402
import e2e_diff  # noqa: E402
import gate  # noqa: E402
import mps_permute  # noqa: E402
import oracle_ablation  # noqa: E402


class TestBenchVerification(unittest.TestCase):
    def test_highs_ambiguous_status_not_collapsed_to_unbounded(self) -> None:
        self.assertEqual(
            bench.parse_highs_model_status("Primal infeasible or unbounded"),
            "INFEASIBLE_OR_UNBOUNDED",
        )
        self.assertEqual(
            bench.parse_highs_model_status("Unbounded or infeasible"),
            "INFEASIBLE_OR_UNBOUNDED",
        )
        self.assertEqual(bench.parse_highs_model_status("Unbounded"), "UNBOUNDED")
        self.assertEqual(bench.parse_highs_model_status("Infeasible"), "INFEASIBLE")
        self.assertEqual(bench.parse_highs_model_status("Optimal"), "OPTIMAL")

    def test_rejects_unbounded_on_known_optimal(self) -> None:
        ok, errs = bench.check_solu_consistency(
            "UNBOUNDED", None, None, bench.SoluEntry("opt", 10.0), has_sol=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("UNBOUNDED" in e for e in errs))

    def test_rejects_ambiguous_on_known_optimal(self) -> None:
        ok, errs = bench.check_solu_consistency(
            "INFEASIBLE_OR_UNBOUNDED", None, None, bench.SoluEntry("opt", 10.0), has_sol=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("INFEASIBLE_OR_UNBOUNDED" in e for e in errs))

    def test_rejects_unbounded_on_known_infeasible(self) -> None:
        ok, errs = bench.check_solu_consistency(
            "UNBOUNDED", None, None, bench.SoluEntry("inf", None), has_sol=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("UNBOUNDED" in e for e in errs))

    def test_rejects_optimal_without_solution_or_bounds(self) -> None:
        ok, errs = bench.check_solu_consistency(
            "OPTIMAL", None, None, bench.SoluEntry("opt", 10.0), has_sol=False
        )
        self.assertFalse(ok)
        self.assertGreaterEqual(len(errs), 3)

        # Even without a .solu entry, claiming OPTIMAL without a .sol file must fail!
        ok2, errs2 = bench.check_solu_consistency("OPTIMAL", 10.0, 10.0, None, has_sol=False)
        self.assertFalse(ok2)
        self.assertTrue(any(".sol" in e for e in errs2))

    def test_rejects_optimal_with_mismatched_bounds(self) -> None:
        ok, errs = bench.check_solu_consistency(
            "OPTIMAL", 12.0, 8.0, bench.SoluEntry("opt", 10.0), has_sol=True
        )
        self.assertFalse(ok)
        self.assertTrue(any("inconsistent bounds" in e for e in errs))

    def test_rejects_unknown_and_error_and_timeout(self) -> None:
        for bad_status in ("UNKNOWN", "ERROR", "TIMEOUT"):
            ok, errs = bench.check_solu_consistency(
                bad_status, None, None, bench.SoluEntry("opt", 10.0), has_sol=False
            )
            self.assertFalse(ok, f"{bad_status} must be rejected")
            self.assertTrue(errs)

    def test_rejects_inverted_bounds(self) -> None:
        ok, errs = bench.check_solu_consistency(
            "TIME_LIMIT", 8.0, 12.0, None, has_sol=True
        )
        self.assertFalse(ok)
        self.assertTrue(any("inverted bounds" in e for e in errs))

    def test_accepts_valid_optimal_and_infeasible(self) -> None:
        ok1, errs1 = bench.check_solu_consistency(
            "OPTIMAL", 10.0, 10.0, bench.SoluEntry("opt", 10.0), has_sol=True
        )
        self.assertTrue(ok1, errs1)

        ok2, errs2 = bench.check_solu_consistency(
            "INFEASIBLE", None, None, bench.SoluEntry("inf", None), has_sol=False
        )
        self.assertTrue(ok2, errs2)

        # Ambiguous INFEASIBLE_OR_UNBOUNDED on known INFEASIBLE is inconclusive (not a crash/contradiction).
        ok3, errs3 = bench.check_solu_consistency(
            "INFEASIBLE_OR_UNBOUNDED", None, None, bench.SoluEntry("inf", None), has_sol=False
        )
        self.assertTrue(ok3, errs3)

    def test_cross_solver_contradiction_caught(self) -> None:
        r_highs = bench.RunResult(
            instance="x",
            solver="highs",
            status="OPTIMAL",
            primal=10.0,
            dual=10.0,
            gap_pct=0.0,
            nodes=1,
            wall_time_s=0.01,
            check_ok=True,
            solchecker_ok=True,
            solu_ok=True,
            errors=[],
        )
        r_bad = bench.RunResult(
            instance="x",
            solver="edt-solver",
            status="UNBOUNDED",
            primal=None,
            dual=None,
            gap_pct=None,
            nodes=1,
            wall_time_s=0.01,
            check_ok=True,
            solchecker_ok=None,
            solu_ok=True,
            errors=[],
        )
        bench.check_cross_solver_consistency([r_highs, r_bad])
        self.assertFalse(r_bad.solu_ok)
        self.assertTrue(any("cross-solver contradiction" in e for e in r_bad.errors))


class TestMetricParsers(unittest.TestCase):
    def test_parse_highs_log_full_with_submip_and_restarts(self) -> None:
        log = """
MIP binkar10_1 has 1026 rows; 2298 cols; 4496 nonzeros; 170 integer variables (170 binary)
Presolving model
1026 rows, 2298 cols, 4496 nonzeros 0s
820 rows, 1866 cols, 3701 nonzeros 0s
Presolve reductions: rows 820(-206); columns 1866(-432); nonzeros 3701(-795) 

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

 J       0       0         0   0.00%   -inf            11494.590043       Large        0      0      0         0     0.0s
         0       0         0   0.00%   6637.188027     11494.590043      42.26%        0      0      3      1014     0.0s
 L       0       0         0   0.00%   6702.632679     6773.130009        1.04%     2103     68      3      3067     0.8s
         0       0         0   0.00%   6702.955096     6747.310015        0.66%      767     53      3      7571     2.0s

Solving report
  Model             binkar10_1
  Status            Time limit reached
  Primal bound      6747.310015
  Dual bound        6702.95509642
  Gap               0.657% (tolerance: 0.01%)
  P-D integral      0.10
  Timing            2.01
                    0.08 (Presolve)
                        MIP    time [calls] = 0.01 [1]
                        subMIP time [calls] = 0.07 [12]
                    1.93 (Solve)
  Nodes             12
  LP iterations     10086
"""
        p = bench.parse_highs_log(log)
        self.assertEqual(p["orig_rows"], 1026)
        self.assertEqual(p["orig_cols"], 2298)
        self.assertEqual(p["orig_nnz"], 4496)
        self.assertEqual(p["presolved_rows"], 820)
        self.assertEqual(p["presolved_cols"], 1866)
        self.assertEqual(p["presolved_nnz"], 3701)
        self.assertAlmostEqual(p["presolve_s"], 0.01)
        self.assertAlmostEqual(p["internal_time_s"], 2.01)
        self.assertEqual(p["nodes"], 12)
        self.assertEqual(p["lp_iters"], 10086)
        self.assertAlmostEqual(p["primal_dual_integral"], 0.10)
        self.assertAlmostEqual(p["root_lp_bound"], 6637.188027)
        self.assertAlmostEqual(p["root_bound_after_cuts"], 6702.955096)
        self.assertAlmostEqual(p["time_to_first_feasible_s"], 0.0)
        self.assertEqual(p["cuts_applied"], 2103 + 767)

    def test_parse_highs_log_presolve_infeasible_and_simple_presolve_time(self) -> None:
        log = """
MIP fixed_infeasible has 1 row; 2 cols; 2 nonzeros; 2 integer variables (0 binary)
Presolve: Infeasible
Solving report
  Status            Infeasible
  P-D integral      0.00
  Timing            0.39
                    0.39 (Presolve)
                    0.00 (Solve)
  Nodes             0
  LP iterations     0
"""
        p = bench.parse_highs_log(log)
        self.assertEqual(p["orig_rows"], 1)
        self.assertEqual(p["orig_cols"], 2)
        self.assertEqual(p["orig_nnz"], 2)
        self.assertEqual(p["presolved_rows"], 0)
        self.assertEqual(p["presolved_cols"], 0)
        self.assertEqual(p["presolved_nnz"], 0)
        self.assertAlmostEqual(p["presolve_s"], 0.39)
        self.assertEqual(p["lp_iters"], 0)

    def test_parse_scip_log_with_display_statistics(self) -> None:
        log = """
original problem has 2298 variables (170 bin, 0 int, 2128 cont) and 1026 constraints
presolved problem has 1413 variables (170 bin, 0 int, 1243 cont) and 810 constraints
Presolving Time: 0.06

SCIP Status        : solving was interrupted [time limit reached]
Solving Time (sec) : 2.00
Solving Nodes      : 27
Primal Bound       : +6.77918002300079e+03 (5 solutions)
Dual Bound         : +6.71466165697168e+03
Gap                : 0.96 %

Total Time         :       2.01
  solving          :       2.00
  presolving       :       0.06 (included in solving)
  reading          :       0.01
Original Problem   :
  Variables        : 2298 (170 binary, 0 integer, 2128 continuous)
  Constraints      : 1026 initial, 1026 maximal
Presolved Problem  :
  Variables        : 1413 (170 binary, 0 integer, 1243 continuous)
  Constraints      : 810 initial, 815 maximal
  Nonzeros         : 3380 constraint, 20 clique table
Conflict Analysis  :       Time      Calls    Success
  strong branching :       0.99          5          1
Separators         :   ExecTime  SetupTime      Calls  RootCalls    Cutoffs    DomReds  FoundCuts ViaPoolAdd  DirectAdd    Applied ViaPoolApp  DirectApp      Conss
  cut pool         :       0.02          -         36         36          -          -       1022       1356          -          -          -          -          -
  aggregation      :       0.13       0.00         20         20          0          0        252        403          0        116        116          0          0
  > cmir           :          -          -          -          -          -          -          -        378          0        101        101          0          -
  gomory           :       0.31       0.00         10         10          0          0        768        951          0          4          4          0          0
Cutselectors       :   ExecTime  SetupTime      Calls  RootCalls   Selected     Forced   Filtered
  hybrid           :       0.01       0.00         19         19        124          2       1302
Primal Heuristics  :   ExecTime  SetupTime      Calls      Found       Best
  strong branching :       0.55          -          -          0          0
  farkasdiving     :       0.08       0.00          1          1          1
LP                 :       Time      Calls Iterations  Iter/call   Iter/sec  Time-0-It Calls-0-It
  primal LP        :       0.00          2          0       0.00          -       0.00          2
  dual LP          :       0.12         31       1902      76.08   16358.62       0.00          6
  diving/probing LP:       0.14         74       1896      25.62   13205.18
  strong branching :       0.60        134      10741      80.16   17967.88          -          -          0
    (at root node) :          -         10        999      99.90          -
Root Node          :
  First LP value   : +6.63718802694313e+03
  First LP Iters   :        660 (57793.35 Iter/sec)
  First LP Time    :       0.01
  Final Dual Bound : +6.71454903351155e+03
Solution           :
  First Solution   : +1.11632100319998e+04   (in run 1, after 1 nodes, 0.08 seconds, depth 151, found by <shiftandpropagate>)
Integrals          :      Total       Avg%
  primal-dual      :      34.69      17.34
"""
        p = bench.parse_scip_log(log)
        self.assertEqual(p["status"], "TIME_LIMIT")
        self.assertAlmostEqual(p["primal"], 6779.18002300079)
        self.assertAlmostEqual(p["dual"], 6714.66165697168)
        self.assertEqual(p["nodes"], 27)
        self.assertAlmostEqual(p["presolve_s"], 0.06)
        self.assertAlmostEqual(p["parse_s"], 0.01)
        self.assertAlmostEqual(p["internal_time_s"], 2.00)
        self.assertEqual(p["orig_rows"], 1026)
        self.assertEqual(p["orig_cols"], 2298)
        self.assertEqual(p["presolved_rows"], 810)
        self.assertEqual(p["presolved_cols"], 1413)
        self.assertEqual(p["presolved_nnz"], 3380)
        # 1902 + 1896 + 10741 = 14539 (must NOT double-count `(at root node)` 999)
        self.assertEqual(p["lp_iters"], 14539)
        # Must use LP section strong branching (0.60), NOT Conflict Analysis (0.99) or Heuristics (0.55)
        self.assertAlmostEqual(p["strong_branch_time_s"], 0.60)
        self.assertEqual(p["cuts_applied"], 126)
        self.assertAlmostEqual(p["root_lp_bound"], 6637.18802694313)
        self.assertAlmostEqual(p["root_lp_s"], 0.01)
        self.assertAlmostEqual(p["root_bound_after_cuts"], 6714.54903351155)
        self.assertAlmostEqual(p["time_to_first_feasible_s"], 0.08)
        # 34.69 %-seconds -> 0.3469 Berthold seconds
        self.assertAlmostEqual(p["primal_dual_integral"], 0.3469, places=6)

    def test_parse_scip_log_presolve_solved(self) -> None:
        log = """
presolving solved problem
Presolving Time: 0.00
SCIP Status        : problem is solved [optimal solution found]
Solving Nodes      : 0
Primal Bound       : +0.00000000000000e+00 (1 solutions)
Dual Bound         : +0.00000000000000e+00
Presolved Problem  :
  Variables        : 0 (0 binary, 0 integer, 0 continuous)
  Constraints      : 3 initial, 3 maximal
  Nonzeros         : 0 constraint, 0 clique table
"""
        p = bench.parse_scip_log(log)
        self.assertEqual(p["status"], "OPTIMAL")
        self.assertTrue(p["presolve_solved"])
        self.assertEqual(p["presolved_rows"], 0)
        self.assertEqual(p["presolved_cols"], 0)
        self.assertEqual(p["presolved_nnz"], 0)

    def test_parse_scip_log_root_solved_dash_final_dual_bound(self) -> None:
        # SCIP 10 prints `Final Dual Bound : -` when closing the problem at the root (nodes == 1).
        log_root_solved = """
SCIP Status        : problem is solved [optimal solution found]
Solving Nodes      : 1
Primal Bound       : +1.50780000000000e+04
Dual Bound         : +1.50780000000000e+04
Root Node          :
  First LP value   : +5.67860708860759e+03
  First LP Time    :       0.01
  Final Dual Bound :          -
"""
        p1 = bench.parse_scip_log(log_root_solved)
        self.assertAlmostEqual(p1["root_lp_bound"], 5678.60708860759)
        self.assertAlmostEqual(p1["root_bound_after_cuts"], 15078.0)

        # When SCIP branched (nodes > 1) and printed `-`, do not silently copy `root_lp_bound`.
        log_branched_dash = """
SCIP Status        : solving was interrupted [time limit reached]
Solving Nodes      : 42
Primal Bound       : +1.00000000000000e+02
Dual Bound         : +9.00000000000000e+01
Root Node          :
  First LP value   : +5.00000000000000e+01
  Final Dual Bound :          -
"""
        p2 = bench.parse_scip_log(log_branched_dash)
        self.assertAlmostEqual(p2["root_lp_bound"], 50.0)
        self.assertIsNone(p2["root_bound_after_cuts"])


class TestResumeSupport(unittest.TestCase):
    def test_resume_skips_completed_and_appends_new_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_resume_test_") as td:
            td_path = Path(td)
            csv_path = td_path / "run.csv"
            inst_a = td_path / "inst_a.mps"
            inst_b = td_path / "inst_b.mps"
            inst_a.write_text("NAME inst_a\nENDATA\n")
            inst_b.write_text("NAME inst_b\nENDATA\n")

            existing = [
                bench.RunResult(
                    instance="inst_a",
                    solver="highs",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=1,
                    wall_time_s=0.05,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    lp_iters=50,
                    root_lp_bound=9.5,
                    presolved_nnz=100,
                ),
                bench.RunResult(
                    instance="inst_a",
                    solver="edt-solver",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=2,
                    wall_time_s=0.08,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    lp_iters=70,
                    root_lp_bound=9.5,
                    presolved_nnz=110,
                ),
            ]
            bench.write_results_csv_atomic(csv_path, existing)
            custom_bin = td_path / "solver_bin"
            custom_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            bench.write_run_metadata_atomic(
                csv_path,
                bench.build_run_metadata(
                    solver_bin=custom_bin,
                    time_limit_s=5.0,
                    seed=42,
                    jobs=1,
                ),
            )

            loaded, completed = bench.load_resume_csv(csv_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(completed, {("inst_a", "highs"), ("inst_a", "edt-solver")})
            self.assertEqual(loaded[0].presolved_nnz, 100)
            self.assertAlmostEqual(loaded[0].root_lp_bound, 9.5)

            called: list[tuple[str, str]] = []

            def fake_eval_one(
                mps, sname, time_limit, seed, solu_map, check_rep, *, solver_bin=None, **_kwargs
            ):
                called.append((bench.instance_name(mps), sname))
                return bench.RunResult(
                    instance=bench.instance_name(mps),
                    solver=sname,
                    status="OPTIMAL",
                    primal=20.0,
                    dual=20.0,
                    gap_pct=0.0,
                    nodes=3,
                    wall_time_s=0.1,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                    lp_iters=120,
                )

            with (
                mock.patch.object(bench, "fetch_tier", return_value=[inst_a, inst_b]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "highs_available", return_value=True),
                mock.patch.object(bench, "solver_version", return_value="test"),
                mock.patch.object(bench, "BENCH_DIR", td_path),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver", "highs"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    resume_csv=csv_path,
                    solver_bin=custom_bin,
                    allow_missing_solchecker=True,
                )
            self.assertEqual(rc, 0)
            self.assertTrue(bench.meta_path_for_csv(csv_path).exists())
            # Only inst_b should have been executed; inst_a was already completed!
            self.assertEqual(set(called), {("inst_b", "highs"), ("inst_b", "edt-solver")})
            with csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                {(r["instance"], r["solver"]) for r in rows},
                {("inst_a", "highs"), ("inst_a", "edt-solver"), ("inst_b", "highs"), ("inst_b", "edt-solver")},
            )


class TestE2EDiffBottlenecks(unittest.TestCase):
    @staticmethod
    def _mk(
        instance: str,
        solver: str,
        *,
        status: str = "TIME_LIMIT",
        primal: float | None = 100.0,
        dual: float | None = 90.0,
        gap_pct: float | None = 10.0,
        nodes: int | None = 100,
        wall_time_s: float = 10.0,
        presolve_s: float | None = 0.1,
        lp_iters: int | None = 10000,
        root_lp_bound: float | None = 90.0,
        root_bound_after_cuts: float | None = 90.0,
        pdi: float | None = 1.0,
    ) -> bench.RunResult:
        return bench.RunResult(
            instance=instance,
            solver=solver,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=gap_pct,
            nodes=nodes,
            wall_time_s=wall_time_s,
            check_ok=True,
            solchecker_ok=True,
            solu_ok=True,
            errors=[],
            presolve_s=presolve_s,
            lp_iters=lp_iters,
            root_lp_bound=root_lp_bound,
            root_bound_after_cuts=root_bound_after_cuts,
            primal_dual_integral=pdi,
        )

    def test_classify_presolve_slow(self) -> None:
        s = self._mk("p1", "edt-solver", presolve_s=3.5, wall_time_s=10.0)
        r = self._mk("p1", "highs", status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0, presolve_s=0.2, wall_time_s=1.0)
        bucket, _ = e2e_diff.classify_bottleneck(s, r, time_limit=10.0)
        self.assertEqual(bucket, "presolve_slow")

        # Also triggers when >3x rival presolve (and >0.5s) even if <25% of time limit
        s2 = self._mk("p2", "edt-solver", presolve_s=1.2, wall_time_s=10.0)
        r2 = self._mk("p2", "highs", status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0, presolve_s=0.1, wall_time_s=1.0)
        bucket2, _ = e2e_diff.classify_bottleneck(s2, r2, time_limit=10.0)
        self.assertEqual(bucket2, "presolve_slow")

    def test_classify_weak_root_bound(self) -> None:
        s = self._mk("r1", "edt-solver", root_lp_bound=50.0, root_bound_after_cuts=55.0, dual=60.0, primal=100.0, gap_pct=40.0)
        r = self._mk("r1", "highs", status="OPTIMAL", root_lp_bound=95.0, root_bound_after_cuts=99.0, dual=100.0, primal=100.0, gap_pct=0.0, wall_time_s=1.0)
        bucket, _ = e2e_diff.classify_bottleneck(s, r, time_limit=10.0)
        self.assertEqual(bucket, "weak_root_bound")

    def test_classify_slow_lp_throughput(self) -> None:
        s = self._mk("l1", "edt-solver", nodes=20, lp_iters=5000, wall_time_s=10.0, root_bound_after_cuts=90.0, dual=95.0, primal=100.0, gap_pct=5.0)
        r = self._mk("l1", "scip", status="OPTIMAL", nodes=50, lp_iters=10000, wall_time_s=1.0, root_bound_after_cuts=90.0, dual=100.0, primal=100.0, gap_pct=0.0)
        bucket, _ = e2e_diff.classify_bottleneck(s, r, time_limit=10.0)
        self.assertEqual(bucket, "slow_lp_throughput")

    def test_classify_excess_nodes(self) -> None:
        s = self._mk("n1", "edt-solver", nodes=5000, lp_iters=100000, wall_time_s=10.0, root_bound_after_cuts=90.0, dual=95.0, primal=100.0, gap_pct=5.0)
        r = self._mk("n1", "highs", status="OPTIMAL", nodes=40, lp_iters=10000, wall_time_s=1.0, root_bound_after_cuts=90.0, dual=100.0, primal=100.0, gap_pct=0.0)
        bucket, _ = e2e_diff.classify_bottleneck(s, r, time_limit=10.0)
        self.assertEqual(bucket, "excess_nodes")

    def test_classify_weak_primal(self) -> None:
        s = self._mk("pr1", "edt-solver", primal=None, dual=99.5, gap_pct=None, root_bound_after_cuts=99.5, nodes=500, lp_iters=50000)
        r = self._mk("pr1", "highs", status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0, root_bound_after_cuts=99.5, nodes=5, lp_iters=500, wall_time_s=0.5)
        bucket, _ = e2e_diff.classify_bottleneck(s, r, time_limit=10.0)
        self.assertEqual(bucket, "weak_primal")

        # Also triggers when primal lags significantly while dual is competitive
        s2 = self._mk("pr2", "edt-solver", primal=130.0, dual=99.5, gap_pct=23.5, root_bound_after_cuts=99.5, nodes=200, lp_iters=20000)
        r2 = self._mk("pr2", "scip", status="TIME_LIMIT", primal=100.0, dual=99.5, gap_pct=0.5, root_bound_after_cuts=99.5, nodes=100, lp_iters=20000)
        bucket2, _ = e2e_diff.classify_bottleneck(s2, r2, time_limit=10.0)
        self.assertEqual(bucket2, "weak_primal")

    def test_format_report_and_record_experiment(self) -> None:
        rows = [
            self._mk("i1", "edt-solver", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=0.5, pdi=0.1),
            self._mk("i1", "highs", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=0.4, pdi=0.1),
            self._mk("i1", "scip", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=0.6, pdi=0.12),
            self._mk("i2", "edt-solver", presolve_s=4.0, wall_time_s=10.0, pdi=5.0),
            self._mk("i2", "highs", status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0, presolve_s=0.1, wall_time_s=1.0, pdi=0.2),
            self._mk("i2", "scip", status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0, presolve_s=0.2, wall_time_s=1.2, pdi=0.3),
        ]
        md, summ = e2e_diff.format_report("test.csv", rows, time_limit=10.0)
        self.assertIn("Summary Scorecard", md)
        self.assertIn("Head-to-Head Matrix", md)
        self.assertIn("Bottleneck Pareto", md)
        self.assertEqual(summ["bottleneck_pareto"]["presolve_slow"], 1)

        with tempfile.TemporaryDirectory(prefix="e2e_ledger_") as td:
            ledger = Path(td) / "experiments.jsonl"
            e2e_diff.record_experiment(
                ledger_path=ledger,
                exp_id="exp_test",
                commit="deadbeef",
                note="unit test",
                csv_paths=[Path("test.csv")],
                summaries=[summ],
            )
            lines = ledger.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["experiment_id"], "exp_test")
            self.assertEqual(rec["git_commit"], "deadbeef")
            self.assertEqual(rec["runs"][0]["bottleneck_pareto"]["presolve_slow"], 1)

    def test_paired_coverage_common_gap_and_exclusions(self) -> None:
        # Four distinct cases requested for paired aggregation accuracy:
        # 1. p_common: both unsolved with finite gaps -> included in common gap (40% vs 20%)
        # 2. p_missing: rival has finite gap (80%), solver missing primal -> excluded from common gap, counted in only_rival_primal & missing_gap_ours
        # 3. p_inf_proof: rival proves INFEASIBLE without primal, solver TIME_LIMIT -> counted in only_rival_proof_no_primal & proofs_only_rival
        # 4. p_rejected: rival fails independent check -> entire pair excluded and named
        rows = [
            self._mk("p_common", "edt-solver", status="TIME_LIMIT", primal=140.0, dual=84.0, gap_pct=40.0),
            self._mk("p_common", "highs", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
            self._mk("p_missing", "edt-solver", status="TIME_LIMIT", primal=None, dual=50.0, gap_pct=None),
            self._mk("p_missing", "highs", status="TIME_LIMIT", primal=250.0, dual=50.0, gap_pct=80.0),
            self._mk("p_inf_proof", "edt-solver", status="TIME_LIMIT", primal=None, dual=None, gap_pct=None),
            self._mk("p_inf_proof", "highs", status="INFEASIBLE", primal=None, dual=None, gap_pct=0.0, wall_time_s=0.3),
            self._mk("p_rejected", "edt-solver", status="TIME_LIMIT", primal=10.0, dual=9.0, gap_pct=10.0),
            bench.RunResult(
                instance="p_rejected",
                solver="highs",
                status="TIME_LIMIT",
                primal=9.0,
                dual=9.0,
                gap_pct=0.0,
                nodes=1,
                wall_time_s=10.0,
                internal_time_s=10.0,
                check_ok=False,
                solchecker_ok=False,
                solu_ok=True,
                errors=["row violation"],
            ),
        ]
        md, summ = e2e_diff.format_report("paired.csv", rows, time_limit=10.0)
        pc = summ["paired_coverage"]["edt-solver_vs_highs"]
        self.assertEqual(pc["valid_pairs"], 3)
        self.assertEqual(pc["both_covered"], 1)
        self.assertEqual(pc["only_ours"], 0)
        self.assertEqual(pc["only_rival"], 2)
        self.assertEqual(pc["only_rival_primal"], 1)
        self.assertEqual(pc["only_rival_proof_no_primal"], 1)
        self.assertEqual(pc["proofs_only_rival"], 1)
        self.assertEqual(pc["common_unsolved_finite_gaps"], 1)
        self.assertAlmostEqual(pc["common_mean_gap_ours_pct"], 40.0)
        self.assertAlmostEqual(pc["common_mean_gap_rival_pct"], 20.0)
        self.assertEqual(pc["missing_gap_ours"], 2)
        self.assertEqual(pc["missing_gap_rival"], 0)
        self.assertEqual(len(pc["excluded_failures"]), 1)
        self.assertEqual(pc["excluded_failures"][0]["instance"], "p_rejected")
        self.assertIn("Paired Coverage & Common-Subset Gap", md)
        self.assertIn("`p_rejected` vs `highs` (highs failed)", md)
        # Unmatched scorecard still shows misleading 25% vs 50%, proving why paired table is needed:
        self.assertEqual(summ["scorecard"]["edt-solver"]["unsolved_gap_n"], 2)
        self.assertEqual(summ["scorecard"]["highs"]["unsolved_gap_n"], 3)
        self.assertEqual(e2e_diff.validate_unique_balanced_pairs(rows), [])
        # Duplicate or unbalanced rows must be flagged:
        warnings = e2e_diff.validate_unique_balanced_pairs(rows + [rows[0]])
        self.assertTrue(any("duplicate" in w for w in warnings))
        # Verify primal/dual decomposition on p_common (primal 140 vs 100, dual 84 vs 80):
        self.assertEqual(pc["gap_decomp_n"], 1)
        self.assertAlmostEqual(pc["primal_contribution"], 23.43, places=2)
        self.assertAlmostEqual(pc["dual_contribution"], -3.43, places=2)
        self.assertAlmostEqual(
            pc["primal_contribution"] + pc["dual_contribution"],
            pc["common_mean_gap_ours_pct"] - pc["common_mean_gap_rival_pct"],
            places=2,
        )
        self.assertIn("Gap Decomp (primal / dual pp)", md)

    def test_weak_root_bound_subbucket_attribution_and_totals(self) -> None:
        # 1. pre_cut_lag: root LP already trails rival (50 vs 95), cuts gain more (+5 vs +4).
        s_pre = self._mk("w_pre", "edt-solver", root_lp_bound=50.0, root_bound_after_cuts=55.0, dual=60.0, primal=100.0, gap_pct=40.0)
        r_pre = self._mk("w_pre", "highs", status="OPTIMAL", root_lp_bound=95.0, root_bound_after_cuts=99.0, dual=100.0, primal=100.0, gap_pct=0.0, wall_time_s=1.0)
        # 2. separation_lag: root LP matches (50 vs 50), rival cuts tighten to 95 while ours reach 55.
        s_sep = self._mk("w_sep", "edt-solver", root_lp_bound=50.0, root_bound_after_cuts=55.0, dual=60.0, primal=100.0, gap_pct=40.0)
        r_sep = self._mk("w_sep", "highs", status="OPTIMAL", root_lp_bound=50.0, root_bound_after_cuts=95.0, dual=100.0, primal=100.0, gap_pct=0.0, wall_time_s=1.0)
        # 3. missing_root_snapshot: solver or rival lacks root_lp_bound / root_bound_after_cuts.
        s_miss = self._mk("w_miss", "edt-solver", root_lp_bound=None, root_bound_after_cuts=55.0, dual=60.0, primal=100.0, gap_pct=40.0)
        r_miss = self._mk("w_miss", "highs", status="OPTIMAL", root_lp_bound=90.0, root_bound_after_cuts=99.0, dual=100.0, primal=100.0, gap_pct=0.0, wall_time_s=1.0)

        for s, r, expected_sub in (
            (s_pre, r_pre, "pre_cut_lag"),
            (s_sep, r_sep, "separation_lag"),
            (s_miss, r_miss, "missing_root_snapshot"),
        ):
            bucket, reason = e2e_diff.classify_bottleneck(s, r, time_limit=10.0)
            self.assertEqual(bucket, "weak_root_bound")
            self.assertIn(f"[{expected_sub}]", reason)
            sub, _ = e2e_diff.classify_weak_root_subbucket(s, r)
            self.assertEqual(sub, expected_sub)

        md, summ = e2e_diff.format_report(
            "weak_root.csv",
            [s_pre, r_pre, s_sep, r_sep, s_miss, r_miss],
            time_limit=10.0,
        )
        self.assertEqual(summ["bottleneck_pareto"]["weak_root_bound"], 3)
        self.assertEqual(
            summ["weak_root_breakdown"],
            {"pre_cut_lag": 1, "separation_lag": 1, "missing_root_snapshot": 1},
        )
        self.assertEqual(
            sum(summ["weak_root_breakdown"].values()),
            summ["bottleneck_pareto"]["weak_root_bound"],
        )
        self.assertIn("`pre_cut_lag`", md)
        self.assertIn("`separation_lag`", md)
        self.assertIn("`missing_root_snapshot`", md)

    def test_gap_decomposition_pure_primal_and_pure_dual(self) -> None:
        # Pure primal lag (same dual=80, primal 160 vs 100 -> gaps 50% vs 20%, diff=+30pp)
        s_p = self._mk("gp", "edt-solver", primal=160.0, dual=80.0, gap_pct=50.0)
        r_p = self._mk("gp", "highs", primal=100.0, dual=80.0, gap_pct=20.0)
        dec_p = e2e_diff.decompose_gap_difference(s_p, r_p)
        self.assertIsNotNone(dec_p)
        assert dec_p is not None
        self.assertAlmostEqual(dec_p[0], 30.0, places=6)
        self.assertAlmostEqual(dec_p[1], 0.0, places=6)

        # Pure dual lag (same primal=100, dual 50 vs 80 -> gaps 50% vs 20%, diff=+30pp)
        s_d = self._mk("gd", "edt-solver", primal=100.0, dual=50.0, gap_pct=50.0)
        r_d = self._mk("gd", "highs", primal=100.0, dual=80.0, gap_pct=20.0)
        dec_d = e2e_diff.decompose_gap_difference(s_d, r_d)
        self.assertIsNotNone(dec_d)
        assert dec_d is not None
        self.assertAlmostEqual(dec_d[0], 0.0, places=6)
        self.assertAlmostEqual(dec_d[1], 30.0, places=6)

        # Missing primal returns None
        s_none = self._mk("gn", "edt-solver", primal=None, dual=50.0, gap_pct=None)
        self.assertIsNone(e2e_diff.decompose_gap_difference(s_none, r_d))

    def test_multilabel_failure_tags_and_cooccurrences(self) -> None:
        # 1. Compound failure: missing feasible + weak root separation + excess nodes + slow LP
        s1 = self._mk(
            "air05_like",
            "edt-solver",
            status="TIME_LIMIT",
            primal=None,
            dual=60.0,
            gap_pct=None,
            nodes=500,
            lp_iters=1000,
            wall_time_s=10.0,
            root_lp_bound=50.0,
            root_bound_after_cuts=55.0,
        )
        r1 = self._mk(
            "air05_like",
            "highs",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=10,
            lp_iters=10000,
            wall_time_s=1.0,
            root_lp_bound=50.0,
            root_bound_after_cuts=95.0,
        )
        tags1 = e2e_diff.classify_failure_tags(s1, r1, time_limit=10.0)
        self.assertEqual(
            tags1,
            ["missing_feasible", "weak_root_separation", "excess_nodes", "slow_lp"],
        )

        # 2. Compound failure: weak primal + weak root pre-cut + presolve slow
        s2 = self._mk(
            "pre_primal",
            "edt-solver",
            status="TIME_LIMIT",
            primal=140.0,
            dual=70.0,
            gap_pct=50.0,
            nodes=20,
            lp_iters=40000,
            wall_time_s=10.0,
            presolve_s=3.5,
            root_lp_bound=60.0,
            root_bound_after_cuts=65.0,
        )
        r2 = self._mk(
            "pre_primal",
            "highs",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=15,
            lp_iters=5000,
            wall_time_s=1.0,
            presolve_s=0.1,
            root_lp_bound=90.0,
            root_bound_after_cuts=95.0,
        )
        tags2 = e2e_diff.classify_failure_tags(s2, r2, time_limit=10.0)
        self.assertEqual(tags2, ["weak_primal", "weak_root_pre_cut", "presolve_slow"])

        # 3. Numerical/unknown status + missing feasible
        s3 = bench.RunResult(
            instance="num_err",
            solver="edt-solver",
            status="UNKNOWN",
            primal=None,
            dual=None,
            gap_pct=None,
            nodes=0,
            wall_time_s=1.0,
            check_ok=False,
            solchecker_ok=None,
            solu_ok=False,
            errors=["numerical error"],
        )
        r3 = self._mk(
            "num_err",
            "highs",
            status="OPTIMAL",
            primal=50.0,
            dual=50.0,
            gap_pct=0.0,
            nodes=1,
            wall_time_s=0.2,
        )
        tags3 = e2e_diff.classify_failure_tags(s3, r3, time_limit=10.0)
        self.assertIn("numerical_unknown", tags3)
        self.assertIn("missing_feasible", tags3)

        md, summ = e2e_diff.format_report("tags.csv", [s1, r1, s2, r2, s3, r3], time_limit=10.0)
        self.assertIn("Multi-Label Failure Tags & Co-Occurrences", md)
        self.assertEqual(summ["failure_tag_counts"]["missing_feasible"], 2)
        self.assertEqual(summ["failure_tag_counts"]["weak_root_separation"], 1)
        self.assertEqual(summ["failure_tag_counts"]["weak_root_pre_cut"], 1)
        self.assertEqual(summ["failure_tag_counts"]["excess_nodes"], 1)
        self.assertEqual(summ["failure_tag_counts"]["slow_lp"], 1)
        self.assertEqual(summ["failure_tag_counts"]["presolve_slow"], 1)
        self.assertEqual(summ["failure_tag_counts"]["numerical_unknown"], 1)
        self.assertIn("missing_feasible + weak_root_separation", summ["failure_tag_cooccurrence"])
        self.assertIn("weak_primal + presolve_slow", summ["failure_tag_cooccurrence"])


class TestFailureSeparationAndRivalGap(unittest.TestCase):
    def test_rival_only_failure_is_informational_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_rival_fail_") as td:
            td_path = Path(td)
            inst = td_path / "near_parallel_rows.mps"
            inst.write_text("NAME near_parallel_rows\nENDATA\n", encoding="utf-8")

            def fake_eval_one(mps, sname, time_limit, seed, solu_map, check_rep, **_kwargs):
                if sname == "edt-solver":
                    return bench.RunResult(
                        instance="near_parallel_rows",
                        solver="edt-solver",
                        status="OPTIMAL",
                        primal=5e9,
                        dual=5e9,
                        gap_pct=0.0,
                        nodes=1,
                        wall_time_s=0.02,
                        check_ok=True,
                        solchecker_ok=True,
                        solu_ok=True,
                        errors=[],
                        orig_rows=2,
                        orig_cols=2,
                        orig_nnz=4,
                    )
                return bench.RunResult(
                    instance="near_parallel_rows",
                    solver="highs",
                    status="INFEASIBLE",
                    primal=None,
                    dual=None,
                    gap_pct=None,
                    nodes=0,
                    wall_time_s=0.01,
                    check_ok=True,
                    solchecker_ok=None,
                    solu_ok=False,
                    errors=["claimed INFEASIBLE on known OPTIMAL (5e9)"],
                    orig_rows=2,
                    orig_cols=2,
                    orig_nnz=4,
                )

            buf = io.StringIO()
            with (
                mock.patch.object(bench, "fetch_tier", return_value=[inst]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "highs_available", return_value=True),
                mock.patch.object(bench, "solver_version", return_value="test"),
                mock.patch.object(bench, "BENCH_DIR", td_path),
                redirect_stdout(buf),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver", "highs"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    allow_missing_solchecker=True,
                )
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("RIVAL FAILURES (informational):", out)
            self.assertNotIn("CANDIDATE FAILURES:", out)
            self.assertNotIn("FAILURES DETECTED:", out)
            self.assertIn("matrix=2x2 (nnz=4)", out)
            self.assertIn("status=INFEASIBLE vs edt-solver=OPTIMAL", out)

    def test_candidate_failure_prints_candidate_failures_and_exits_one(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_cand_fail_") as td:
            td_path = Path(td)
            inst = td_path / "bad_inst.mps"
            inst.write_text("NAME bad_inst\nENDATA\n", encoding="utf-8")

            def fake_eval_one(mps, sname, time_limit, seed, solu_map, check_rep, **_kwargs):
                if sname == "edt-solver":
                    return bench.RunResult(
                        instance="bad_inst",
                        solver="edt-solver",
                        status="INFEASIBLE",
                        primal=None,
                        dual=None,
                        gap_pct=None,
                        nodes=1,
                        wall_time_s=0.02,
                        check_ok=True,
                        solchecker_ok=None,
                        solu_ok=False,
                        errors=["claimed INFEASIBLE on known OPTIMAL (10.0)"],
                    )
                return bench.RunResult(
                    instance="bad_inst",
                    solver="highs",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=1,
                    wall_time_s=0.01,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                )

            buf = io.StringIO()
            with (
                mock.patch.object(bench, "fetch_tier", return_value=[inst]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "highs_available", return_value=True),
                mock.patch.object(bench, "solver_version", return_value="test"),
                mock.patch.object(bench, "BENCH_DIR", td_path),
                redirect_stdout(buf),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver", "highs"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    allow_missing_solchecker=True,
                )
            out = buf.getvalue()
            self.assertEqual(rc, 1)
            self.assertIn("CANDIDATE FAILURES:", out)
            self.assertNotIn("RIVAL FAILURES (informational):", out)

    def test_rival_gap_builds_highs_options_and_scip_flags_and_records_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_rival_gap_") as td:
            td_path = Path(td)
            mps = td_path / "m.mps"
            mps.write_text("NAME m\nENDATA\n", encoding="utf-8")

            # HiGHS options file + CLI flags
            h_cmd = bench.build_highs_cmd(mps, 10.0, 42, td_path / "h.sol", td_path, rival_gap=1e-6)
            self.assertIn("--options_file", h_cmd)
            opt_path = Path(h_cmd[h_cmd.index("--options_file") + 1])
            self.assertTrue(opt_path.exists())
            self.assertIn("mip_rel_gap = 1e-06", opt_path.read_text(encoding="utf-8"))

            h_cmd_default = bench.build_highs_cmd(mps, 10.0, 42, td_path / "h.sol", td_path, rival_gap=None)
            self.assertNotIn("--options_file", h_cmd_default)

            # SCIP `-c "set limits gap ..."` flag
            s_cmd = bench.build_scip_cmd(mps, 10.0, 42, td_path / "s.sol", rival_gap=1e-6)
            self.assertIn("set limits gap 1e-06", s_cmd)
            self.assertLess(s_cmd.index("set limits gap 1e-06"), s_cmd.index("optimize"))

            s_cmd_default = bench.build_scip_cmd(mps, 10.0, 42, td_path / "s.sol", rival_gap=None)
            self.assertFalse(any("set limits gap" in tok for tok in s_cmd_default))

            # Ledger records rival_gap
            seen_gaps: list[float | None] = []

            def fake_eval_one(mps_p, sname, tl, seed, solu_map, check_rep, rival_gap=None, **_kwargs):
                seen_gaps.append(rival_gap)
                return bench.RunResult(
                    instance="m",
                    solver=sname,
                    status="OPTIMAL",
                    primal=1.0,
                    dual=1.0,
                    gap_pct=0.0,
                    nodes=1,
                    wall_time_s=0.05,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                )

            with (
                mock.patch.object(bench, "fetch_tier", return_value=[mps]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "highs_available", return_value=True),
                mock.patch.object(bench, "solver_version", return_value="test"),
                mock.patch.object(bench, "BENCH_DIR", td_path),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver", "highs"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    rival_gap=1e-6,
                    allow_missing_solchecker=True,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_gaps, [1e-6, 1e-6])
            ledger_lines = (td_path / "results" / "experiments.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(ledger_lines), 2)
            for line in ledger_lines:
                self.assertAlmostEqual(json.loads(line)["rival_gap"], 1e-6)


class TestBenchLpSyntheticGenerator(unittest.TestCase):
    def test_synthetic_lp_generation_validity_structure_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory(prefix="synth_lp_a_") as d1, tempfile.TemporaryDirectory(
            prefix="synth_lp_b_"
        ) as d2:
            p1, p2 = Path(d1), Path(d2)
            m1 = bench_lp.generate_synth_suite(p1, seed=77, blocks=5, coupling=0.04, scale="small")
            m2 = bench_lp.generate_synth_suite(p2, seed=77, blocks=5, coupling=0.04, scale="small")
            self.assertEqual(m1, m2)
            self.assertEqual(len(m1["instances"]), 4)
            by_fam = {rec["family"]: rec for rec in m1["instances"]}
            self.assertEqual(set(by_fam.keys()), set(bench_lp.ALL_FAMILIES))
            self.assertEqual(by_fam["block_diag"]["blocks"], 5)
            self.assertAlmostEqual(by_fam["block_diag"]["coupling"], 0.04)
            self.assertGreaterEqual(by_fam["hyper_sparse"]["m"], 2000)
            self.assertLessEqual(by_fam["hyper_sparse"]["nnz_per_col"], 4.5)

            for rec in m1["instances"]:
                f1 = p1 / rec["file"]
                f2 = p2 / rec["file"]
                self.assertTrue(f1.exists())
                # Bit-exact determinism under fixed seed
                txt1 = f1.read_text(encoding="utf-8")
                self.assertEqual(txt1, f2.read_text(encoding="utf-8"))
                # Valid MPS section structure
                for section in ("NAME", "ROWS", "COLUMNS", "RHS", "BOUNDS", "ENDATA"):
                    self.assertIn(section, txt1)
                # Row count matches manifest (excluding N OBJ)
                rows_sec = txt1.split("ROWS\n", 1)[1].split("COLUMNS\n", 1)[0].strip().splitlines()
                self.assertEqual(len(rows_sec) - 1, rec["m"])
                # Bound count matches column count
                bnds_sec = txt1.split("BOUNDS\n", 1)[1].split("ENDATA", 1)[0].strip().splitlines()
                self.assertEqual(len(bnds_sec), rec["n"])

            # Verify objective agreement & relaxation helper
            agree, _, _ = bench_lp.check_lp_objective_agreement(100.0, 100.0 + 1e-7)
            self.assertTrue(agree)
            disagree, _, _ = bench_lp.check_lp_objective_agreement(100.0, 100.1)
            self.assertFalse(disagree)

            mip_mps = p1 / "tiny_mip.mps"
            mip_mps.write_text(
                "NAME tiny\nROWS\n N OBJ\n L R1\nCOLUMNS\n"
                "    M0 'MARKER' 'INTORG'\n    X1 OBJ 1.0\n    X1 R1 1.0\n    M1 'MARKER' 'INTEND'\n"
                "RHS\n    RHS1 R1 1.0\nBOUNDS\n BV BND1 X1\nENDATA\n",
                encoding="utf-8",
            )
            rel_mps = bench_lp.relax_mps_to_lp(mip_mps, p1 / "tiny_lp.mps")
            rel_txt = rel_mps.read_text(encoding="utf-8")
            self.assertNotIn("INTORG", rel_txt)
            self.assertNotIn("BV ", rel_txt)
            self.assertIn("UP BND1", rel_txt)

            # Parse solver lp output line
            parsed = bench_lp.parse_solver_lp_output(
                "instance=foo status=Optimal obj=-1.250000000000e+01 safe_dual=Some(-12.5) iters=42 time=0.0123s"
            )
            self.assertEqual(parsed["status"], "OPTIMAL")
            self.assertAlmostEqual(parsed["obj"], -12.5)
            self.assertAlmostEqual(parsed["safe_dual"], -12.5)
            self.assertEqual(parsed["iters"], 42)


class TestOracleAndCutAblation(unittest.TestCase):
    @staticmethod
    def _mk(
        instance: str,
        solver: str,
        *,
        status: str = "TIME_LIMIT",
        primal: float | None = 100.0,
        dual: float | None = 80.0,
        gap_pct: float | None = 20.0,
        nodes: int | None = 1,
        wall_time_s: float = 10.0,
        lp_iters: int | None = 1000,
        cuts_s: float | None = 0.2,
        root_lp_bound: float | None = 70.0,
        root_bound_after_cuts: float | None = 80.0,
        ttf: float | None = None,
    ) -> bench.RunResult:
        return bench.RunResult(
            instance=instance,
            solver=solver,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=gap_pct,
            nodes=nodes,
            wall_time_s=wall_time_s,
            check_ok=True,
            solchecker_ok=True,
            solu_ok=True,
            errors=[],
            lp_iters=lp_iters,
            cuts_s=cuts_s,
            root_lp_bound=root_lp_bound,
            root_bound_after_cuts=root_bound_after_cuts,
            time_to_first_feasible_s=ttf,
        )

    def test_portfolio_oracles_and_realizable_time_sliced_math(self) -> None:
        # K = 2 configs, T = 10s -> slice_budget = 5.0s
        # inst1: cfgA solves in 2.0s (within 5s slice -> realizable solved at 2*2=4.0s); cfgB times out
        # inst2: cfgB solves in 8.0s (> 5s slice -> config oracle solves, realizable does NOT solve!)
        # inst3: neither solves; cfgA has better primal (100 vs 120), cfgB has stronger dual (95 vs 80)
        #        -> virtual-best primal+dual gap = |100-95|/100 = 5.0% (strictly better than both single configs!)
        # inst4: neither solves; cfgA primal=50, cfgB dual=50 -> virtual-best closes instance!
        cfg_a = {
            "inst1": self._mk("inst1", "edt-solver", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=2.0),
            "inst2": self._mk("inst2", "edt-solver", status="TIME_LIMIT", primal=None, dual=40.0, gap_pct=None, wall_time_s=10.0),
            "inst3": self._mk("inst3", "edt-solver", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0, wall_time_s=10.0, ttf=1.0),
            "inst4": self._mk("inst4", "edt-solver", status="TIME_LIMIT", primal=50.0, dual=40.0, gap_pct=20.0, wall_time_s=10.0, ttf=6.0),
        }
        cfg_b = {
            "inst1": self._mk("inst1", "edt-solver", status="TIME_LIMIT", primal=12.0, dual=8.0, gap_pct=33.3, wall_time_s=10.0),
            "inst2": self._mk("inst2", "edt-solver", status="OPTIMAL", primal=50.0, dual=50.0, gap_pct=0.0, wall_time_s=8.0),
            "inst3": self._mk("inst3", "edt-solver", status="TIME_LIMIT", primal=120.0, dual=95.0, gap_pct=20.83, wall_time_s=10.0, ttf=7.0),
            "inst4": self._mk("inst4", "edt-solver", status="TIME_LIMIT", primal=60.0, dual=50.0, gap_pct=16.67, wall_time_s=10.0, ttf=8.0),
        }

        rep = oracle_ablation.compute_portfolio_analysis(
            {"cfgA": cfg_a, "cfgB": cfg_b}, time_limit=10.0
        )
        # Config oracle solves inst1 + inst2 = 2/4
        self.assertEqual(rep["config_oracle"]["solved"], 2)
        # Primal oracle covers all 4/4 instances
        self.assertEqual(rep["primal_oracle"]["feasible_or_proven"], 4)
        # Virtual-best primal+dual closes inst1, inst2, AND inst4 = 3/4, with inst3 gap = 5.0%
        self.assertEqual(rep["dual_oracle"]["virtual_best_closed"], 3)
        self.assertAlmostEqual(rep["dual_oracle"]["virtual_best_mean_unsolved_gap_pct"], 5.0, places=2)
        # Realizable T/K (5.0s slice) solves ONLY inst1 (2.0s <= 5.0s, round-robin wall = 4.0s); NOT inst2 (8.0s > 5.0s)
        self.assertEqual(rep["realizable_portfolio"]["mode"], "simulated_time_slice")
        self.assertEqual(rep["realizable_portfolio"]["solved"], 1)
        self.assertEqual(rep["realizable_portfolio"]["oracle_headroom_solved"], 1)
        # Feasible within 5.0s slice: inst1 (solved at 2s) and inst3 (ttf=1.0s <= 5s) -> 2/4
        self.assertEqual(rep["realizable_portfolio"]["feasible_or_proven"], 2)
        md = oracle_ablation.format_portfolio_markdown(rep)
        self.assertIn("Configuration Oracle", md)
        self.assertIn("Realizable T/K Portfolio", md)

    def test_cut_ablation_marginal_gain_and_cost_aggregation(self) -> None:
        # Two instances, optimum=100, root_lp_bound=50 (gap to close = 50)
        # Baseline reaches root_bound_after_cuts=90 on i1 (wall 1.0s, iters 500) and 80 on i2 (wall 1.2s, iters 600)
        # Disabling cmir drops i1 to 70 (-20 gain -> +40pp gap closed!) and i2 to 75 (-5 gain -> +10pp); wall drops 0.3s+0.2s
        # Disabling gmi leaves i1 at 90 (0 gain) and raises i2 to 82 (-2 hurt) while costing +0.1s each
        baseline = {
            "i1": self._mk("i1", "edt-solver", primal=100.0, dual=90.0, root_lp_bound=50.0, root_bound_after_cuts=90.0, wall_time_s=1.0, cuts_s=0.4, lp_iters=500),
            "i2": self._mk("i2", "edt-solver", primal=100.0, dual=80.0, root_lp_bound=50.0, root_bound_after_cuts=80.0, wall_time_s=1.2, cuts_s=0.5, lp_iters=600),
        }
        no_cmir = {
            "i1": self._mk("i1", "edt-solver", primal=100.0, dual=70.0, root_lp_bound=50.0, root_bound_after_cuts=70.0, wall_time_s=0.7, cuts_s=0.1, lp_iters=350),
            "i2": self._mk("i2", "edt-solver", primal=100.0, dual=75.0, root_lp_bound=50.0, root_bound_after_cuts=75.0, wall_time_s=1.0, cuts_s=0.3, lp_iters=500),
        }
        no_gmi = {
            "i1": self._mk("i1", "edt-solver", primal=100.0, dual=90.0, root_lp_bound=50.0, root_bound_after_cuts=90.0, wall_time_s=0.9, cuts_s=0.3, lp_iters=450),
            "i2": self._mk("i2", "edt-solver", primal=100.0, dual=82.0, root_lp_bound=50.0, root_bound_after_cuts=82.0, wall_time_s=1.1, cuts_s=0.4, lp_iters=550),
        }

        rep = oracle_ablation.compute_cut_ablation(baseline, {"cmir": no_cmir, "gmi": no_gmi})
        by_fam = {f["family"]: f for f in rep["families"]}
        cmir = by_fam["cmir"]
        self.assertEqual(cmir["paired_instances"], 2)
        self.assertEqual(cmir["improved_count"], 2)
        self.assertEqual(cmir["hurt_count"], 0)
        self.assertAlmostEqual(cmir["mean_marginal_bound_gain"], 12.5)
        self.assertAlmostEqual(cmir["mean_marginal_gap_closed_pp"], 25.0)
        self.assertAlmostEqual(cmir["total_marginal_wall_time_s"], 0.5)
        self.assertAlmostEqual(cmir["mean_marginal_lp_iters"], 125.0)

        gmi = by_fam["gmi"]
        self.assertEqual(gmi["improved_count"], 0)
        self.assertEqual(gmi["hurt_count"], 1)
        self.assertEqual(gmi["neutral_count"], 1)
        self.assertAlmostEqual(gmi["mean_marginal_bound_gain"], -1.0)
        self.assertAlmostEqual(gmi["total_marginal_wall_time_s"], 0.2)

        md = oracle_ablation.format_cut_ablation_markdown(rep)
        self.assertIn("Leave-One-Out Cut-Family Marginal Attribution", md)
        self.assertIn("`cmir`", md)
        self.assertIn("`gmi`", md)


class TestExperimentRegistrySchema(unittest.TestCase):
    def test_registry_jsonl_schema_and_generalization_gate(self) -> None:
        reg_path = Path(__file__).resolve().parent / "studies" / "registry.jsonl"
        self.assertTrue(reg_path.exists())
        lines = [ln for ln in reg_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 5)
        required_fields = (
            "id",
            "date",
            "status",
            "hypothesis",
            "math_property",
            "synthetic_test",
            "runtime_detection",
            "absent_fallback_cost",
            "family_transfer",
            "evidence",
        )
        seen_ids: set[str] = set()
        statuses: set[str] = set()
        for ln in lines:
            rec = json.loads(ln)
            for k in required_fields:
                self.assertIn(k, rec, f"missing field {k} in {rec.get('id')}")
                self.assertTrue(rec[k], f"empty field {k} in {rec.get('id')}")
            self.assertNotIn(rec["id"], seen_ids)
            seen_ids.add(rec["id"])
            self.assertIn(rec["status"], {"promoted", "prototyped", "rejected", "planned"})
            statuses.add(rec["status"])
            self.assertIsInstance(rec["evidence"], dict)
            self.assertIn("baseline_commit", rec["evidence"])
            self.assertIn("measured", rec["evidence"])
        self.assertTrue({"promoted", "prototyped", "rejected", "planned"}.issubset(statuses))


class TestSolverBinFlag(unittest.TestCase):
    def test_bench_run_propagates_solver_bin_and_preserves_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_solver_bin_") as td:
            td_path = Path(td)
            mps = td_path / "m.mps"
            mps.write_text("NAME m\nENDATA\n", encoding="utf-8")
            custom_bin = td_path / "custom_solver"
            custom_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            seen_bins: list[Path | None] = []
            seen_ver_bins: list[Path | None] = []

            def fake_eval_one(
                mps_p,
                sname,
                tl,
                seed,
                solu_map,
                check_rep,
                *,
                rival_gap=None,
                solver_bin=None,
                **_kwargs,
            ):
                seen_bins.append(solver_bin)
                return bench.RunResult(
                    instance="m",
                    solver=sname,
                    status="OPTIMAL",
                    primal=1.0,
                    dual=1.0,
                    gap_pct=0.0,
                    nodes=1,
                    wall_time_s=0.05,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                )

            def fake_version(sname, *, solver_bin=None):
                seen_ver_bins.append(solver_bin)
                return "solver-dev-opt"

            with (
                mock.patch.object(bench, "fetch_tier", return_value=[mps]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "solver_version", side_effect=fake_version),
                mock.patch.object(bench, "BENCH_DIR", td_path),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    solver_bin=custom_bin,
                    allow_missing_solchecker=True,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_bins, [custom_bin])
            self.assertTrue(all(b == custom_bin for b in seen_ver_bins))

            # Verify run_rust_solver invokes custom_bin directly when provided
            captured_cmds: list[list[str]] = []

            def fake_measured(cmd, **kwargs):
                captured_cmds.append(cmd)
                json_idx = cmd.index("--json-out") + 1
                Path(cmd[json_idx]).write_text(
                    json.dumps({"status": "TIME_LIMIT", "nodes": 3, "wall_time_s": 0.1}),
                    encoding="utf-8",
                )
                return bench.MeasuredProcessResult(
                    returncode=2,
                    stdout="",
                    stderr="",
                    wall_time_s=0.1,
                    cpu_time_s=0.09,
                    peak_rss_mb=12.0,
                    timed_out=False,
                    signal_name=None,
                )

            with mock.patch.object(bench, "run_subprocess_measured", side_effect=fake_measured):
                res, _ = bench.run_rust_solver(mps, 5.0, 42, td_path, solver_bin=custom_bin)
            self.assertEqual(res["status"], "TIME_LIMIT")
            self.assertEqual(captured_cmds[0][0], str(custom_bin))
            self.assertIn("--trace-jsonl", captured_cmds[0])


class TestGateFunnelAndStratification(unittest.TestCase):
    @staticmethod
    def _mk(
        instance: str,
        solver: str = "edt-solver",
        *,
        status: str = "TIME_LIMIT",
        primal: float | None = 100.0,
        dual: float | None = 80.0,
        gap_pct: float | None = 20.0,
        nodes: int | None = 50,
        lp_iters: int | None = None,
        wall_time_s: float = 10.0,
        presolve_s: float | None = 0.2,
        pdi: float | None = 5.0,
        presolved_rows: int | None = None,
        presolved_cols: int | None = None,
        presolved_nnz: int | None = None,
        root_lp_bound: float | None = None,
        root_bound_after_cuts: float | None = None,
        failed: bool = False,
    ) -> bench.RunResult:
        return bench.RunResult(
            instance=instance,
            solver=solver,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=gap_pct,
            nodes=nodes,
            lp_iters=lp_iters,
            wall_time_s=wall_time_s,
            check_ok=not failed,
            solchecker_ok=True if (primal is not None and not failed) else (False if failed else None),
            solu_ok=not failed,
            errors=["synthetic failure"] if failed else [],
            presolve_s=presolve_s,
            primal_dual_integral=pdi,
            presolved_rows=presolved_rows,
            presolved_cols=presolved_cols,
            presolved_nnz=presolved_nnz,
            root_lp_bound=root_lp_bound,
            root_bound_after_cuts=root_bound_after_cuts,
        )

    def test_extract_family_prefix_groups_miplib_families(self) -> None:
        self.assertEqual(gate.extract_family_prefix("neos-3754480-nidda"), "neos")
        self.assertEqual(gate.extract_family_prefix("neos17"), "neos")
        self.assertEqual(gate.extract_family_prefix("dano3_3"), "dano")
        self.assertEqual(gate.extract_family_prefix("dano3_5"), "dano")
        self.assertEqual(gate.extract_family_prefix("bab2"), "bab")
        self.assertEqual(gate.extract_family_prefix("bab6"), "bab")
        self.assertEqual(gate.extract_family_prefix("50v-10"), "50v")
        self.assertEqual(gate.extract_family_prefix("n5-3"), "n")

    def test_stratification_proportions_family_spread_and_determinism(self) -> None:
        # Build synthetic 240-instance dataset matching real strata counts:
        # 15 fast_solvable, 20 rival_solvable, 54 root_lp_stuck, 151 hard_tree (96 feas + 55 miss)
        names: list[str] = []
        results: dict[str, dict[str, bench.RunResult]] = {}

        def add_inst(name: str, s: bench.RunResult, h: bench.RunResult) -> None:
            names.append(name)
            results[name] = {"edt-solver": s, "highs": h}

        # Include a large family (`neos-*`) and 2-member families (`pair00a`/`pair00b`)
        for i in range(15):
            nm = f"fast{i:02d}" if i >= 3 else f"neos-fast-{i}"
            add_inst(
                nm,
                self._mk(nm, status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, nodes=10, wall_time_s=1.0),
                self._mk(nm, solver="highs", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=0.5),
            )
        for i in range(20):
            nm = f"rival{i:02d}" if i >= 4 else f"neos-rival-{i}"
            # Make 2 of the rival_solvable also root-LP-stuck for our solver
            s_nodes = 1 if i < 2 else 200
            add_inst(
                nm,
                self._mk(nm, status="TIME_LIMIT", primal=None, dual=5.0, gap_pct=None, nodes=s_nodes),
                self._mk(nm, solver="highs", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=2.0),
            )
        for i in range(54):
            nm = f"neos-stuck-{i:02d}" if i < 12 else f"stuckfam{i // 2:02d}_{i % 2}"
            add_inst(
                nm,
                self._mk(nm, status="TIME_LIMIT", primal=None, dual=None, gap_pct=None, nodes=1),
                self._mk(nm, solver="highs", status="TIME_LIMIT", primal=50.0, dual=10.0, gap_pct=80.0),
            )
        for i in range(96):
            nm = f"neos-hf-{i:02d}" if i < 24 else f"hffam{i // 2:02d}_{i % 2}"
            add_inst(
                nm,
                self._mk(nm, status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0, nodes=500),
                self._mk(nm, solver="highs", status="TIME_LIMIT", primal=95.0, dual=85.0, gap_pct=10.5),
            )
        for i in range(55):
            nm = f"neos-hm-{i:02d}" if i < 16 else f"hmfam{i // 2:02d}_{i % 2}"
            add_inst(
                nm,
                self._mk(nm, status="TIME_LIMIT", primal=None, dual=80.0, gap_pct=None, nodes=300),
                self._mk(nm, solver="highs", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
            )

        p1 = gate.build_stratified_order(names, results)
        p2 = gate.build_stratified_order(list(reversed(names)), results)
        self.assertEqual(p1["order_240"], p2["order_240"])
        self.assertEqual(len(p1["order_240"]), 240)
        self.assertEqual(len(set(p1["order_240"])), 240)
        lp_stuck_set = set(p1["lp_stuck_56"])
        expected_s1 = [x for x in p1["order_240"] if x not in lp_stuck_set][:48]
        self.assertEqual(p1["stage1_48"], expected_s1)
        self.assertTrue(all(x not in lp_stuck_set for x in p1["stage1_48"]))
        self.assertEqual(len(p1["anchor_60"]), 60)
        # Anchor-60 must contain all 15 fast_solvable + all 20 rival_solvable + 25 hard/root_stuck
        self.assertEqual(p1["anchor_summary"]["fast_solvable"], 15)
        self.assertEqual(p1["anchor_summary"]["rival_solvable"], 20)
        self.assertEqual(
            p1["anchor_summary"]["root_lp_stuck"] + p1["anchor_summary"]["hard_tree"], 25
        )
        # lp_stuck_56 includes all 54 root_lp_stuck + 2 rival_solvable that were root-LP-stuck = 56
        self.assertEqual(len(p1["lp_stuck_56"]), 56)

        # Every prefix (24, 48, 96, 240) has exact proportional strata mix within ±1
        for k_str in ("24", "48", "96", "240"):
            k = int(k_str)
            ps = p1["prefix_summary"][k_str]
            self.assertEqual(ps["n"], k)
            self.assertAlmostEqual(ps["fast_solvable"], 15 * k / 240, delta=1.0)
            self.assertAlmostEqual(ps["rival_solvable"], 20 * k / 240, delta=1.0)
            self.assertAlmostEqual(ps["root_lp_stuck"], 54 * k / 240, delta=1.0)
            self.assertAlmostEqual(ps["hard_tree"], 151 * k / 240, delta=1.0)
        # Family diversity in first 48: neos is ~59/240 ≈ 12, never dominating the prefix
        neos_48 = sum(1 for x in p1["stage1_48"] if gate.extract_family_prefix(x) == "neos")
        self.assertGreaterEqual(neos_48, 9)
        self.assertLessEqual(neos_48, 15)

    def test_generated_tier2_stratified_order_json_valid(self) -> None:
        self.assertTrue(gate.STRATIFIED_ORDER_PATH.exists())
        data = gate.load_stratified_order(gate.STRATIFIED_ORDER_PATH)
        self.assertEqual(data["total_instances"], 240)
        self.assertEqual(len(data["order_240"]), 240)
        self.assertEqual(len(set(data["order_240"])), 240)
        self.assertEqual(len(data["stage1_48"]), 48)
        self.assertEqual(len(data["anchor_60"]), 60)
        self.assertGreaterEqual(len(data["lp_stuck_56"]), 50)
        for k in ("24", "48", "96", "240"):
            self.assertIn(k, data["prefix_summary"])

    def test_paired_bootstrap_ci_determinism_and_signs(self) -> None:
        pos = [0.5, 0.7, 0.4, 0.6, 0.8, 0.55, 0.65, 0.45, 0.5, 0.6]
        c1 = gate.paired_bootstrap_ci(pos, stat="mean", n_boot=2000, seed=2026)
        c2 = gate.paired_bootstrap_ci(pos, stat="mean", n_boot=2000, seed=2026)
        self.assertEqual(c1, c2)
        self.assertGreater(c1["ci_lo"], 0.0)
        self.assertGreater(c1["ci_hi"], c1["ci_lo"])

        neg = [-v for v in pos]
        cn = gate.paired_bootstrap_ci(neg, stat="mean", n_boot=2000, seed=2026)
        self.assertLess(cn["ci_hi"], 0.0)

        sum_ci = gate.paired_bootstrap_ci([1.0, 1.0, 0.0, 1.0, 1.0], stat="sum", n_boot=500, seed=7)
        self.assertAlmostEqual(sum_ci["point"], 4.0)
        self.assertGreaterEqual(sum_ci["ci_lo"], 0.0)

        empty = gate.paired_bootstrap_ci([])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["point"])

        single = gate.paired_bootstrap_ci([2.5])
        self.assertEqual(single["point"], 2.5)
        self.assertEqual(single["ci_lo"], 2.5)
        self.assertEqual(single["ci_hi"], 2.5)

    def test_stage1_verdict_rules_pass_and_all_reject_triggers(self) -> None:
        names = [f"i{i:02d}" for i in range(12)]
        base = {
            n: self._mk(
                n,
                status="OPTIMAL" if i < 3 else "TIME_LIMIT",
                primal=100.0 if i < 9 else None,
                dual=100.0 if i < 3 else 80.0,
                gap_pct=0.0 if i < 3 else (20.0 if i < 9 else None),
                nodes=100,
                presolve_s=1.0,
            )
            for i, n in enumerate(names)
        }

        # Identical candidate -> PASS
        rep_ok = gate.evaluate_stage1_verdict(base, dict(base), instances=names)
        self.assertEqual(rep_ok["verdict"], "PASS")
        self.assertEqual(rep_ok["candidate_failures"], 0)

        # 1. Candidate failure -> REJECT
        cand_fail = dict(base)
        cand_fail["i00"] = self._mk("i00", failed=True)
        self.assertEqual(gate.evaluate_stage1_verdict(base, cand_fail, names)["verdict"], "REJECT")

        # 2. Feasible drop <= -2 -> REJECT
        cand_feas = dict(base)
        cand_feas["i04"] = self._mk("i04", primal=None, dual=80.0, gap_pct=None, presolve_s=1.0)
        cand_feas["i05"] = self._mk("i05", primal=None, dual=80.0, gap_pct=None, presolve_s=1.0)
        rep_feas = gate.evaluate_stage1_verdict(base, cand_feas, names)
        self.assertEqual(rep_feas["verdict"], "REJECT")
        self.assertEqual(rep_feas["feasible_delta"], -2)

        # 3. Solved drop <= -2 -> REJECT
        cand_sol = dict(base)
        cand_sol["i00"] = self._mk("i00", status="TIME_LIMIT", primal=101.0, dual=99.0, gap_pct=2.0, presolve_s=1.0)
        cand_sol["i01"] = self._mk("i01", status="TIME_LIMIT", primal=101.0, dual=99.0, gap_pct=2.0, presolve_s=1.0)
        rep_sol = gate.evaluate_stage1_verdict(base, cand_sol, names)
        self.assertEqual(rep_sol["verdict"], "REJECT")
        self.assertEqual(rep_sol["solved_delta"], -2)

        cand_pre = {n: self._mk(n, status=r.status, primal=r.primal, dual=r.dual, gap_pct=r.gap_pct, presolve_s=1.20) for n, r in base.items()}
        rep_pre = gate.evaluate_stage1_verdict(base, cand_pre, names)
        self.assertEqual(rep_pre["verdict"], "PASS")
        self.assertGreater(rep_pre["presolve_ratio"], 1.15)
        self.assertTrue(any("presolve_ratio" in w for w in rep_pre["warnings"]))
        buf_pre = io.StringIO()
        with redirect_stdout(buf_pre):
            gate.print_stage1_summary(rep_pre)
        self.assertIn("Warnings", buf_pre.getvalue())
        self.assertIn("presolve_ratio", buf_pre.getvalue())

        # 5. Common gap > +1.0pp with regressed > improved -> REJECT
        cand_gap = dict(base)
        for nm in ("i03", "i04", "i05", "i06"):
            cand_gap[nm] = self._mk(nm, primal=105.0, dual=80.0, gap_pct=24.0, presolve_s=1.0)
        rep_gap = gate.evaluate_stage1_verdict(base, cand_gap, names)
        self.assertEqual(rep_gap["verdict"], "REJECT")
        self.assertGreater(rep_gap["common_gap_delta_pp"], 1.0)
        self.assertGreater(rep_gap["regressed_count"], rep_gap["improved_count"])

    def test_stage2_early_reject_accept_and_reject_neutral_rules(self) -> None:
        order = [f"inst_{i:02d}" for i in range(48)]
        base = {
            n: self._mk(
                n,
                status="OPTIMAL" if i % 12 == 0 else "TIME_LIMIT",
                primal=100.0 if i % 3 != 2 else None,
                dual=100.0 if i % 12 == 0 else 80.0,
                gap_pct=0.0 if i % 12 == 0 else (20.0 if i % 3 != 2 else None),
                wall_time_s=2.0 if i % 12 == 0 else 10.0,
                presolve_s=0.5,
                pdi=5.0,
            )
            for i, n in enumerate(order)
        }

        # Case A: Neutral change (identical) -> CONTINUE at 24, REJECT_NEUTRAL at 48
        rep_neutral = gate.replay_sequential_batches(
            base, dict(base), order, batch_sizes=(24, 48), n_boot=500, boot_seed=42
        )
        self.assertEqual(rep_neutral["batches"][0]["verdict"], "CONTINUE")
        self.assertEqual(rep_neutral["verdict"], "REJECT_NEUTRAL")
        self.assertEqual(rep_neutral["decision_batch"], 48)

        # Case B: Clear net win (PDI drops by -0.8 across all instances) -> CONTINUE at 24, ACCEPT at 48
        cand_win = {
            n: self._mk(
                n,
                status=r.status,
                primal=r.primal,
                dual=r.dual,
                gap_pct=max(0.0, r.gap_pct - 2.0) if r.gap_pct is not None and r.status != "OPTIMAL" else r.gap_pct,
                wall_time_s=r.wall_time_s,
                presolve_s=0.5,
                pdi=4.2,
            )
            for n, r in base.items()
        }
        rep_win = gate.replay_sequential_batches(
            base, cand_win, order, batch_sizes=(24, 48), n_boot=500, boot_seed=42
        )
        self.assertEqual(rep_win["batches"][0]["verdict"], "CONTINUE")
        self.assertEqual(rep_win["verdict"], "ACCEPT")
        self.assertEqual(rep_win["decision_batch"], 48)

        # Case C: Early reject at Batch 1 (n=24) due to strictly worse PDI CI
        cand_bad_pdi = {
            n: self._mk(
                n,
                status=r.status,
                primal=r.primal,
                dual=r.dual,
                gap_pct=r.gap_pct,
                wall_time_s=r.wall_time_s,
                presolve_s=0.5,
                pdi=6.0,
            )
            for n, r in base.items()
        }
        rep_bad_pdi = gate.replay_sequential_batches(
            base, cand_bad_pdi, order, batch_sizes=(24, 48), n_boot=500, boot_seed=42
        )
        self.assertEqual(rep_bad_pdi["verdict"], "EARLY_REJECT")
        self.assertEqual(rep_bad_pdi["decision_batch"], 24)

        # Case D: Early reject at Batch 1 (n=24) due to presolve > 20% regression
        cand_slow_pre = {
            n: self._mk(
                n,
                status=r.status,
                primal=r.primal,
                dual=r.dual,
                gap_pct=r.gap_pct,
                wall_time_s=r.wall_time_s,
                presolve_s=0.65,
                pdi=5.0,
            )
            for n, r in base.items()
        }
        rep_slow_pre = gate.replay_sequential_batches(
            base, cand_slow_pre, order, batch_sizes=(24, 48), n_boot=500, boot_seed=42
        )
        self.assertEqual(rep_slow_pre["verdict"], "EARLY_REJECT")
        self.assertEqual(rep_slow_pre["decision_batch"], 24)

        # Case E: Early reject at Batch 1 (n=24) due to candidate failure
        cand_fail = dict(cand_win)
        cand_fail[order[0]] = self._mk(order[0], failed=True)
        rep_fail = gate.replay_sequential_batches(
            base, cand_fail, order, batch_sizes=(24, 48), n_boot=500, boot_seed=42
        )
        self.assertEqual(rep_fail["verdict"], "EARLY_REJECT")
        self.assertEqual(rep_fail["decision_batch"], 24)

        # Case F: Early reject at Batch 1 (n=24) due to delta_feasible <= -2
        cand_drop_feas = dict(base)
        cand_drop_feas[order[1]] = self._mk(order[1], primal=None, dual=80.0, gap_pct=None, presolve_s=0.5, pdi=5.0)
        cand_drop_feas[order[3]] = self._mk(order[3], primal=None, dual=80.0, gap_pct=None, presolve_s=0.5, pdi=5.0)
        rep_drop_feas = gate.replay_sequential_batches(
            base, cand_drop_feas, order, batch_sizes=(24, 48), n_boot=500, boot_seed=42
        )
        self.assertEqual(rep_drop_feas["verdict"], "EARLY_REJECT")
        self.assertEqual(rep_drop_feas["decision_batch"], 24)

    def test_anchor_csv_resume_and_cross_seed_noise_floor(self) -> None:
        rows = [
            (42, self._mk("a", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, nodes=10, wall_time_s=1.0, pdi=0.2)),
            (42, self._mk("b", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0, nodes=200, wall_time_s=30.0, pdi=8.0)),
            (43, self._mk("a", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, nodes=12, wall_time_s=1.2, pdi=0.25)),
            (43, self._mk("b", status="TIME_LIMIT", primal=100.0, dual=82.0, gap_pct=18.0, nodes=220, wall_time_s=30.0, pdi=7.5)),
            (44, self._mk("a", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, nodes=11, wall_time_s=1.1, pdi=0.22)),
            (44, self._mk("b", status="TIME_LIMIT", primal=100.0, dual=81.0, gap_pct=19.0, nodes=210, wall_time_s=30.0, pdi=7.8)),
        ]
        with tempfile.TemporaryDirectory(prefix="gate_anchor_") as td:
            p = Path(td) / "anchor.csv"
            gate.write_anchor_csv_atomic(p, rows)
            loaded, done = gate.load_anchor_csv(p)
            self.assertEqual(len(loaded), 6)
            self.assertEqual(len(done), 6)
            self.assertIn(("a", 42), done)
            self.assertIn(("b", 44), done)
            summ = gate.summarize_anchor_seeds(loaded, [42, 43, 44], time_limit=30.0)
            self.assertEqual(len(summ["per_seed"]), 3)
            self.assertAlmostEqual(summ["noise_floor"]["solved"]["mean"], 1.0)
            self.assertAlmostEqual(summ["noise_floor"]["solved"]["std"], 0.0)
            self.assertGreater(summ["noise_floor"]["mean_pdi"]["std"], 0.0)

    def test_ablate_33_components_and_fast_gate_delegation(self) -> None:
        self.assertEqual(len(ablate.ALL_PRESOLVE), 12)
        self.assertEqual(len(ablate.ALL_CUTS), 8)
        self.assertEqual(len(ablate.ALL_HEURISTICS), 9)
        self.assertEqual(len(ablate.ALL_OTHER), 4)
        self.assertEqual(len(ablate.ALL_COMPONENTS), 33)
        self.assertEqual(len(set(ablate.ALL_COMPONENTS)), 33)
        self.assertIn("integer_div", ablate.ALL_PRESOLVE)
        self.assertIn("barrier", ablate.ALL_OTHER)
        self.assertIn("mcf_cuts", ablate.ALL_CUTS)

        # Verify `--fast-gate` delegates cleanly to `gate.run_stage1_instances`
        calls: list[str | None] = []

        def fake_stage1(names, solver_bin, **kwargs):
            calls.append(kwargs.get("disable"))
            return [
                self._mk(n, status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0, presolve_s=0.2)
                for n in names
            ]

        buf = io.StringIO()
        with (
            mock.patch.object(gate, "run_stage1_instances", side_effect=fake_stage1),
            redirect_stdout(buf),
        ):
            rc = ablate.main(["--fast-gate", "--n", "4", "--components", "cmir,gmi"])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [None, "cmir", "gmi"])
        out = buf.getvalue()
        self.assertIn("Fast-Gate Ablation (Stage 1)", out)
        self.assertIn("`- cmir`", out)
        self.assertIn("`- gmi`", out)

    def test_stage2_interleaved_baseline_bin_alternates_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_interleaved_") as td:
            root = Path(td)
            base_bin = root / "solver_base"
            cand_bin = root / "solver_cand"
            base_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            cand_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            order_path = root / "order.json"
            order_names = [f"inst{i}" for i in range(4)]
            order_path.write_text(json.dumps({"order_240": order_names}), encoding="utf-8")
            out_cand = root / "cand.csv"
            out_base = root / "base.csv"

            call_order: list[tuple[str, str]] = []

            def fake_eval(mps: Path, binary: Path, **kwargs):
                inst = mps.stem
                tag = "B" if binary == base_bin.resolve() else "C"
                call_order.append((inst, tag))
                pdi = 5.0 if tag == "B" else 3.0
                gap = 10.0 if tag == "B" else 5.0
                return self._mk(inst, status="TIME_LIMIT", primal=100.0, dual=90.0, gap_pct=gap, pdi=pdi, presolve_s=0.1)

            fake_mps = {n: root / f"{n}.mps" for n in order_names}
            buf = io.StringIO()
            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value=fake_mps),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(buf),
            ):
                rc = gate.main([
                    "stage2",
                    "--batches", "4",
                    "--jobs", "1",
                    "--baseline-bin", str(base_bin),
                    "--baseline-out", str(out_base),
                    "--solver-bin", str(cand_bin),
                    "--out", str(out_cand),
                    "--order-json", str(order_path),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(
                call_order,
                [
                    ("inst0", "B"), ("inst0", "C"),
                    ("inst1", "C"), ("inst1", "B"),
                    ("inst2", "B"), ("inst2", "C"),
                    ("inst3", "C"), ("inst3", "B"),
                ],
            )
            self.assertTrue(out_base.exists())
            self.assertTrue(out_cand.exists())
            self.assertTrue(bench.meta_path_for_csv(out_base).exists())
            self.assertTrue(bench.meta_path_for_csv(out_cand).exists())
            self.assertIn("ACCEPT", buf.getvalue())

    def test_stage2_single_primary_metric_and_bonferroni_alpha(self) -> None:
        noisy = [-0.4, 0.2, -0.3, 0.1, -0.5, 0.3, -0.2, 0.0, -0.1, 0.2, -0.3, 0.1]
        ci95 = gate.paired_bootstrap_ci(noisy, n_boot=2000, seed=7, confidence=0.95)
        ci9875 = gate.paired_bootstrap_ci(noisy, n_boot=2000, seed=7, confidence=0.9875)
        self.assertLessEqual(ci9875["ci_lo"], ci95["ci_lo"])
        self.assertGreaterEqual(ci9875["ci_hi"], ci95["ci_hi"])

        sgm_fast = gate.paired_sgm_ratio_ci([4.0, 5.0, 6.0, 8.0], [1.0, 2.0, 2.5, 3.0], n_boot=500, seed=7)
        sgm_same = gate.paired_sgm_ratio_ci([4.0, 5.0, 6.0, 8.0], [4.0, 5.0, 6.0, 8.0], n_boot=500, seed=7)
        self.assertLess(sgm_fast["ci_hi"], 1.0)
        self.assertAlmostEqual(sgm_same["point"], 1.0, places=12)
        self.assertAlmostEqual(sgm_same["ci_lo"], 1.0, places=12)
        self.assertAlmostEqual(sgm_same["ci_hi"], 1.0, places=12)

        order = [f"m_{i:02d}" for i in range(48)]
        base = {
            n: self._mk(
                n,
                status="OPTIMAL" if i < 12 else "TIME_LIMIT",
                primal=100.0 if i < 36 else None,
                dual=100.0 if i < 12 else 80.0,
                gap_pct=0.0 if i < 12 else (20.0 if i < 36 else None),
                wall_time_s=4.0 if i < 12 else 10.0,
                presolve_s=0.3,
                pdi=5.0,
            )
            for i, n in enumerate(order)
        }

        rep_4looks = gate.evaluate_stage2_batch(
            base, dict(base), order, is_final_batch=True, allow_accept=True, n_boot=200, num_looks=4
        )
        self.assertAlmostEqual(rep_4looks["confidence"], 0.9875, places=9)
        self.assertEqual(rep_4looks["num_looks"], 4)

        cand_solved_only = dict(base)
        cand_solved_only[order[12]] = self._mk(
            order[12], status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0, wall_time_s=9.0, presolve_s=0.3, pdi=5.0
        )
        rep_sol = gate.evaluate_stage2_batch(
            base, cand_solved_only, order, is_final_batch=True, allow_accept=True, n_boot=400, primary_metric="pdi"
        )
        self.assertEqual(rep_sol["delta_solved"], 1)
        self.assertEqual(rep_sol["verdict"], "REJECT_NEUTRAL")

        cand_feas_only = dict(base)
        for idx in (36, 37):
            cand_feas_only[order[idx]] = self._mk(
                order[idx], status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0, wall_time_s=10.0, presolve_s=0.3, pdi=5.0
            )
        rep_feas = gate.evaluate_stage2_batch(
            base, cand_feas_only, order, is_final_batch=True, allow_accept=True, n_boot=400, primary_metric="pdi"
        )
        self.assertEqual(rep_feas["delta_feasible"], 2)
        self.assertEqual(rep_feas["verdict"], "REJECT_NEUTRAL")

        cand_fast_only = {
            n: self._mk(
                n,
                status=r.status,
                primal=r.primal,
                dual=r.dual,
                gap_pct=r.gap_pct,
                wall_time_s=1.0 if r.status == "OPTIMAL" else 10.0,
                presolve_s=0.3,
                pdi=5.0,
            )
            for n, r in base.items()
        }
        rep_fast_pdi = gate.evaluate_stage2_batch(
            base, cand_fast_only, order, is_final_batch=True, allow_accept=True, n_boot=400, primary_metric="pdi"
        )
        self.assertLess(rep_fast_pdi["sgm_time_ratio"], 0.98)
        self.assertEqual(rep_fast_pdi["verdict"], "REJECT_NEUTRAL")

        rep_fast_sgm = gate.evaluate_stage2_batch(
            base, cand_fast_only, order, is_final_batch=True, allow_accept=True, n_boot=400, primary_metric="sgm_time"
        )
        self.assertEqual(rep_fast_sgm["verdict"], "ACCEPT")
        self.assertLess(rep_fast_sgm["ci_sgm_ratio"]["ci_hi"], 1.0)

        cand_slow = {
            n: self._mk(
                n,
                status=r.status,
                primal=r.primal,
                dual=r.dual,
                gap_pct=r.gap_pct,
                wall_time_s=8.0 if r.status == "OPTIMAL" else 10.0,
                presolve_s=0.3,
                pdi=5.0,
            )
            for n, r in base.items()
        }
        rep_slow_sgm = gate.evaluate_stage2_batch(
            base, cand_slow, order[:24], is_final_batch=False, allow_accept=False, n_boot=400, primary_metric="sgm_time"
        )
        self.assertEqual(rep_slow_sgm["verdict"], "EARLY_REJECT")

        cand_gap_only = {
            n: self._mk(
                n,
                status=r.status,
                primal=r.primal,
                dual=r.dual,
                gap_pct=15.0 if r.gap_pct == 20.0 else r.gap_pct,
                wall_time_s=r.wall_time_s,
                presolve_s=0.3,
                pdi=5.0,
            )
            for n, r in base.items()
        }
        rep_gap_under_pdi = gate.evaluate_stage2_batch(
            base, cand_gap_only, order, is_final_batch=True, allow_accept=True, n_boot=400, primary_metric="pdi"
        )
        self.assertEqual(rep_gap_under_pdi["verdict"], "REJECT_NEUTRAL")
        rep_gap_under_gap = gate.evaluate_stage2_batch(
            base, cand_gap_only, order, is_final_batch=True, allow_accept=True, n_boot=400, primary_metric="gap"
        )
        self.assertEqual(rep_gap_under_gap["verdict"], "ACCEPT")

    def test_classify_det_pair_and_first_divergence(self) -> None:
        base_opt = self._mk(
            "p1",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=12,
            lp_iters=450,
            wall_time_s=1.2,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=92.0,
            root_bound_after_cuts=96.5,
        )
        cand_untouched = self._mk(
            "p1",
            status="OPTIMAL",
            primal=100.0 + 5e-10,
            dual=100.0 - 5e-10,
            gap_pct=0.0,
            nodes=12,
            lp_iters=450,
            wall_time_s=1.6,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=92.0 + 1e-10,
            root_bound_after_cuts=96.5,
        )
        self.assertEqual(gate.classify_det_pair(base_opt, cand_untouched, 10.0), ("untouched", None))

        base_nl = self._mk(
            "p_nl",
            status="NODE_LIMIT",
            primal=110.0,
            dual=95.0,
            gap_pct=13.63,
            nodes=500,
            lp_iters=15000,
            wall_time_s=2.0,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=90.0,
            root_bound_after_cuts=93.0,
        )
        cand_nl = self._mk(
            "p_nl",
            status="NODE_LIMIT",
            primal=110.0,
            dual=95.0,
            gap_pct=13.63,
            nodes=500,
            lp_iters=15000,
            wall_time_s=2.4,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=90.0,
            root_bound_after_cuts=93.0,
        )
        self.assertEqual(gate.classify_det_pair(base_nl, cand_nl, 10.0), ("untouched", None))

        cand_pre = self._mk(
            "p1",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=10,
            lp_iters=400,
            presolved_rows=39,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=93.0,
            root_bound_after_cuts=97.0,
        )
        self.assertEqual(gate.classify_det_pair(base_opt, cand_pre, 10.0), ("changed", "presolve"))

        cand_root_lp = self._mk(
            "p1",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=12,
            lp_iters=450,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=92.001,
            root_bound_after_cuts=96.5,
        )
        self.assertEqual(gate.classify_det_pair(base_opt, cand_root_lp, 10.0), ("changed", "root"))

        cand_root_cuts = self._mk(
            "p1",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=12,
            lp_iters=450,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=92.0,
            root_bound_after_cuts=97.0,
        )
        self.assertEqual(gate.classify_det_pair(base_opt, cand_root_cuts, 10.0), ("changed", "root"))

        cand_tree = self._mk(
            "p1",
            status="OPTIMAL",
            primal=100.0,
            dual=100.0,
            gap_pct=0.0,
            nodes=14,
            lp_iters=450,
            presolved_rows=40,
            presolved_cols=60,
            presolved_nnz=240,
            root_lp_bound=92.0,
            root_bound_after_cuts=96.5,
        )
        self.assertEqual(gate.classify_det_pair(base_opt, cand_tree, 10.0), ("changed", "tree"))

        base_tl = self._mk("p_tl", status="TIME_LIMIT", nodes=100, lp_iters=5000, root_lp_bound=80.0)
        cand_tl = self._mk("p_tl", status="TIME_LIMIT", nodes=100, lp_iters=5000, root_lp_bound=80.0)
        self.assertEqual(gate.classify_det_pair(base_tl, cand_tl, 10.0), ("changed", "tree"))

    def test_collapse_untouched_eliminates_wall_clock_noise_and_deterministic_cli(self) -> None:
        names = [f"u_{i}" for i in range(6)]
        base: dict[str, bench.RunResult] = {}
        cand: dict[str, bench.RunResult] = {}
        for i, n in enumerate(names):
            tb = 1.0 + 0.5 * i
            tc = tb * 1.25
            base[n] = self._mk(
                n,
                status="OPTIMAL",
                primal=50.0,
                dual=50.0,
                gap_pct=0.0,
                nodes=20 + i,
                lp_iters=400 + 10 * i,
                wall_time_s=tb,
                pdi=0.20,
                presolved_rows=30,
                presolved_cols=40,
                presolved_nnz=120,
                root_lp_bound=48.0,
                root_bound_after_cuts=49.0,
            )
            cand[n] = self._mk(
                n,
                status="OPTIMAL",
                primal=50.0,
                dual=50.0,
                gap_pct=0.0,
                nodes=20 + i,
                lp_iters=400 + 10 * i,
                wall_time_s=tc,
                pdi=0.28,
                presolved_rows=30,
                presolved_cols=40,
                presolved_nnz=120,
                root_lp_bound=48.0,
                root_bound_after_cuts=49.0,
            )

        raw = gate.evaluate_stage2_batch(
            base, cand, names, is_final_batch=True, allow_accept=True, n_boot=300, collapse_untouched=False
        )
        self.assertGreater(raw["sgm_time_ratio"], 1.02)
        self.assertGreater(raw["ci_pdi"]["point"], 0.05)
        self.assertEqual(raw["n_untouched"], 6)
        self.assertEqual(raw["n_changed"], 0)
        self.assertIsNone(raw["sgm_ratio_changed"])

        col = gate.evaluate_stage2_batch(
            base, cand, names, is_final_batch=True, allow_accept=True, n_boot=300, collapse_untouched=True
        )
        self.assertAlmostEqual(col["sgm_time_ratio"], 1.0, places=12)
        self.assertAlmostEqual(col["ci_sgm_ratio"]["point"], 1.0, places=12)
        self.assertAlmostEqual(col["ci_sgm_ratio"]["ci_lo"], 1.0, places=12)
        self.assertAlmostEqual(col["ci_sgm_ratio"]["ci_hi"], 1.0, places=12)
        self.assertAlmostEqual(col["ci_pdi"]["point"], 0.0, places=12)
        self.assertAlmostEqual(col["sgm_time_base_s"], col["sgm_time_cand_s"], places=12)
        expected_mid = [
            math.sqrt((base[n].wall_time_s + 10.0) * (cand[n].wall_time_s + 10.0)) - 10.0
            for n in names
        ]
        self.assertAlmostEqual(
            col["sgm_time_base_s"], bench.shifted_geom_mean(expected_mid, shift=10.0), places=9
        )
        self.assertAlmostEqual(col["untouched_cpu_ratio"], 1.25, places=6)
        self.assertEqual(col["verdict"], "EARLY_REJECT")
        self.assertTrue(any("untouched_cpu_ratio" in r for r in col["reasons"]))

        mix_names = names + ["ch_pre", "ch_root", "ch_tree"]
        base["ch_pre"] = self._mk(
            "ch_pre", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=6.0, presolved_rows=50
        )
        cand["ch_pre"] = self._mk(
            "ch_pre", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=2.0, presolved_rows=40
        )
        base["ch_root"] = self._mk(
            "ch_root", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=6.0, root_lp_bound=8.0
        )
        cand["ch_root"] = self._mk(
            "ch_root", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=2.0, root_lp_bound=9.0
        )
        base["ch_tree"] = self._mk(
            "ch_tree", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=6.0, nodes=100
        )
        cand["ch_tree"] = self._mk(
            "ch_tree", status="OPTIMAL", primal=10.0, dual=10.0, gap_pct=0.0, wall_time_s=2.0, nodes=50
        )
        mix = gate.evaluate_stage2_batch(
            base, cand, mix_names, is_final_batch=True, allow_accept=True, n_boot=300, collapse_untouched=True
        )
        self.assertEqual(mix["n_untouched"], 6)
        self.assertEqual(mix["n_changed"], 3)
        self.assertEqual(mix["divergence_counts"], {"presolve": 1, "root": 1, "tree": 1})
        self.assertAlmostEqual(mix["sgm_ratio_changed"], (2.0 + 10.0) / (6.0 + 10.0), places=9)

        with tempfile.TemporaryDirectory(prefix="gate_det_stage2_") as td:
            root = Path(td)
            cand_bin = root / "solver_cand"
            cand_bin.write_bytes(b"cand")
            base_csv = root / "base.csv"
            out_csv = root / "cand.csv"
            order_path = root / "order.json"
            order_path.write_text(json.dumps({"order_240": names[:5]}), encoding="utf-8")
            bench.write_results_csv_atomic(base_csv, [base[n] for n in names[:5]])
            fake_mps = {n: root / f"{n}.mps" for n in names[:5]}
            seen_det: list[bool] = []
            seen_lp_limits: list[int | None] = []
            seen_node_limits: list[int | None] = []

            def fake_eval(mps: Path, binary: Path, **kwargs):
                seen_det.append(bool(kwargs.get("deterministic")))
                seen_lp_limits.append(kwargs.get("lp_iteration_limit"))
                seen_node_limits.append(kwargs.get("node_limit"))
                return cand[mps.stem]

            buf = io.StringIO()
            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value=fake_mps),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(buf),
            ):
                rc = gate.main([
                    "stage2",
                    "--batches", "5",
                    "--jobs", "1",
                    "--deterministic",
                    "--lp-iteration-limit", "15000",
                    "--baseline-csv", str(base_csv),
                    "--solver-bin", str(cand_bin),
                    "--out", str(out_csv),
                    "--order-json", str(order_path),
                ])
            self.assertEqual(rc, 1)
            self.assertEqual(seen_det, [True, True, True, True, True])
            self.assertEqual(seen_lp_limits, [15000, 15000, 15000, 15000, 15000])
            self.assertEqual(seen_node_limits, [None, None, None, None, None])
            self.assertIn("collapse_untouched=ON", buf.getvalue())
            meta = json.loads(bench.meta_path_for_csv(out_csv).read_text(encoding="utf-8"))
            self.assertTrue(meta["deterministic"])
            self.assertEqual(meta["lp_iteration_limit"], 15000)
            self.assertIsNone(meta["node_limit"])
            ledger = root / "results" / "experiments.jsonl"
            entry = json.loads(ledger.read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertTrue(entry["collapse_untouched"])
            self.assertTrue(entry["limits"]["deterministic"])
            self.assertEqual(entry["limits"]["lp_iteration_limit"], 15000)
            self.assertIsNone(entry["limits"]["node_limit"])
            self.assertEqual(entry["n_untouched"], 5)
            self.assertEqual(entry["verdict"], "EARLY_REJECT")
            self.assertAlmostEqual(entry["untouched_cpu_ratio"], 1.25, places=4)

    def test_stage2_deterministic_requires_work_limit_and_forwards_interleaved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_det_guard_") as td:
            root = Path(td)
            base_bin = root / "solver_base"
            cand_bin = root / "solver_cand"
            base_bin.write_bytes(b"base")
            cand_bin.write_bytes(b"cand")
            names = ["d0", "d1", "d2", "d3"]
            order_path = root / "order.json"
            order_path.write_text(json.dumps({"order_240": names}), encoding="utf-8")
            base_csv = root / "base.csv"
            out_csv = root / "cand.csv"
            out_base = root / "inter_base.csv"
            out_inter = root / "inter_cand.csv"
            bench.write_results_csv_atomic(
                base_csv,
                [self._mk(n, status="NODE_LIMIT", nodes=500, lp_iters=2000) for n in names],
            )
            fake_mps = {n: root / f"{n}.mps" for n in names}
            seen_calls: list[tuple[bool, int | None, int | None]] = []

            def fake_eval(mps: Path, binary: Path, **kwargs):
                seen_calls.append(
                    (
                        bool(kwargs.get("deterministic")),
                        kwargs.get("node_limit"),
                        kwargs.get("lp_iteration_limit"),
                    )
                )
                return self._mk(mps.stem, status="NODE_LIMIT", nodes=500, lp_iters=2000)

            err_buf = io.StringIO()
            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value=fake_mps),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stderr(err_buf),
                redirect_stdout(io.StringIO()),
            ):
                rc_err = gate.main([
                    "stage2",
                    "--batches", "4",
                    "--jobs", "1",
                    "--deterministic",
                    "--baseline-csv", str(base_csv),
                    "--solver-bin", str(cand_bin),
                    "--out", str(out_csv),
                    "--order-json", str(order_path),
                ])
            self.assertEqual(rc_err, 2)
            self.assertIn("--node-limit", err_buf.getvalue())
            self.assertIn("--lp-iteration-limit", err_buf.getvalue())
            self.assertEqual(seen_calls, [])
            self.assertFalse(bench.meta_path_for_csv(out_csv).exists())

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value=fake_mps),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                rc_ok = gate.main([
                    "stage2",
                    "--batches", "4",
                    "--jobs", "1",
                    "--deterministic",
                    "--node-limit", "500",
                    "--baseline-bin", str(base_bin),
                    "--baseline-out", str(out_base),
                    "--solver-bin", str(cand_bin),
                    "--out", str(out_inter),
                    "--order-json", str(order_path),
                ])
            self.assertEqual(rc_ok, 1)
            self.assertEqual(len(seen_calls), 8)
            self.assertTrue(all(c == (True, 500, None) for c in seen_calls))
            for p in (out_base, out_inter):
                meta = json.loads(bench.meta_path_for_csv(p).read_text(encoding="utf-8"))
                self.assertTrue(meta["deterministic"])
                self.assertEqual(meta["node_limit"], 500)
                self.assertIsNone(meta["lp_iteration_limit"])
            ledger = root / "results" / "experiments.jsonl"
            entry = json.loads(ledger.read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertEqual(entry["limits"]["node_limit"], 500)
            self.assertIsNone(entry["limits"]["lp_iteration_limit"])

    def test_stage2_unsolved_bounds_head_to_head(self) -> None:
        base = {
            "p_better": self._mk("p_better", status="TIME_LIMIT", primal=120.0, dual=80.0, gap_pct=33.33),
            "p_worse": self._mk("p_worse", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
            "p_gain": self._mk("p_gain", status="TIME_LIMIT", primal=None, dual=80.0, gap_pct=None),
            "p_lose": self._mk("p_lose", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
            "d_better": self._mk("d_better", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
            "d_worse": self._mk("d_worse", status="TIME_LIMIT", primal=100.0, dual=85.0, gap_pct=15.0),
            "solved": self._mk("solved", status="OPTIMAL", primal=50.0, dual=50.0, gap_pct=0.0, wall_time_s=1.0),
            "failed": self._mk("failed", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
        }
        cand = {
            "p_better": self._mk("p_better", status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0),
            "p_worse": self._mk("p_worse", status="TIME_LIMIT", primal=110.0, dual=80.0, gap_pct=27.27),
            "p_gain": self._mk("p_gain", status="TIME_LIMIT", primal=105.0, dual=80.0, gap_pct=23.81),
            "p_lose": self._mk("p_lose", status="TIME_LIMIT", primal=None, dual=80.0, gap_pct=None),
            "d_better": self._mk("d_better", status="TIME_LIMIT", primal=100.0, dual=90.0, gap_pct=10.0),
            "d_worse": self._mk("d_worse", status="TIME_LIMIT", primal=100.0, dual=75.0, gap_pct=25.0),
            "solved": self._mk("solved", status="OPTIMAL", primal=50.0, dual=50.0, gap_pct=0.0, wall_time_s=0.9),
            "failed": self._mk("failed", status="TIME_LIMIT", primal=90.0, dual=85.0, gap_pct=5.5, failed=True),
        }
        rep = gate.evaluate_stage2_batch(
            base, cand, list(base.keys()), is_final_batch=True, allow_accept=True, n_boot=200
        )
        ub = rep["unsolved_bounds"]
        self.assertEqual(ub["common_unsolved"], 6)
        self.assertEqual(ub["primal_better"], 2)
        self.assertEqual(ub["primal_worse"], 2)
        self.assertEqual(ub["dual_better"], 1)
        self.assertEqual(ub["dual_worse"], 1)
        expected_mean = ((20.0 - 33.33) + (27.27 - 20.0) + (10.0 - 20.0) + (25.0 - 15.0)) / 4.0
        self.assertAlmostEqual(ub["mean_gap_delta_pp"], expected_mean, places=6)

    def test_stage2_aa_false_accept_rate_below_5pct(self) -> None:
        order = [f"aa_{i:02d}" for i in range(48)]
        n_trials = 200
        rng = random.Random(20260417)
        false_accepts = {"pdi": 0, "sgm_time": 0}

        for trial in range(n_trials):
            base: dict[str, bench.RunResult] = {}
            cand: dict[str, bench.RunResult] = {}
            for i, name in enumerate(order):
                sign = rng.choice((-1.0, 1.0))
                pre_delta = sign * rng.uniform(-0.02, 0.02)
                if i % 4 == 0:
                    if rng.random() < 0.08:
                        arm_a = self._mk(
                            name, status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0,
                            wall_time_s=8.5, presolve_s=0.2, pdi=1.4,
                        )
                        arm_b = self._mk(
                            name, status="TIME_LIMIT", primal=102.0, dual=99.0, gap_pct=2.94,
                            wall_time_s=10.0, presolve_s=0.2, pdi=2.1,
                        )
                        base[name], cand[name] = (arm_a, arm_b) if sign > 0 else (arm_b, arm_a)
                    else:
                        t0 = 1.0 + (i % 7) * 0.8
                        t_noise = math.exp(abs(rng.gauss(0.0, 0.15)))
                        tb = max(0.05, min(9.8, t0))
                        tc = max(0.05, min(9.8, t0 * t_noise))
                        pdi_noise = abs(rng.gauss(0.0, 0.15))
                        arm_a = self._mk(
                            name, status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0,
                            wall_time_s=tb, presolve_s=0.2, pdi=0.8,
                        )
                        arm_b = self._mk(
                            name, status="OPTIMAL", primal=100.0, dual=100.0, gap_pct=0.0,
                            wall_time_s=tc, presolve_s=max(0.01, 0.2 + pre_delta), pdi=0.8 + pdi_noise,
                        )
                        base[name], cand[name] = (arm_a, arm_b) if sign > 0 else (arm_b, arm_a)
                elif i % 4 == 3:
                    if rng.random() < 0.08:
                        arm_a = self._mk(
                            name, status="TIME_LIMIT", primal=140.0, dual=80.0, gap_pct=42.86,
                            wall_time_s=10.0, presolve_s=0.2, pdi=6.5,
                        )
                        arm_b = self._mk(
                            name, status="TIME_LIMIT", primal=None, dual=80.0, gap_pct=None,
                            wall_time_s=10.0, presolve_s=0.2, pdi=9.5,
                        )
                        base[name], cand[name] = (arm_a, arm_b) if sign > 0 else (arm_b, arm_a)
                    else:
                        pdi_d = sign * abs(rng.gauss(0.0, 0.35))
                        base[name] = self._mk(
                            name, status="TIME_LIMIT", primal=None, dual=80.0, gap_pct=None,
                            wall_time_s=10.0, presolve_s=0.2, pdi=9.0,
                        )
                        cand[name] = self._mk(
                            name, status="TIME_LIMIT", primal=None, dual=80.0, gap_pct=None,
                            wall_time_s=10.0, presolve_s=max(0.01, 0.2 + pre_delta), pdi=max(0.0, 9.0 + pdi_d),
                        )
                else:
                    pdi_d = sign * abs(rng.gauss(0.0, 0.40))
                    gap_d = sign * abs(rng.gauss(0.0, 2.5))
                    base[name] = self._mk(
                        name, status="TIME_LIMIT", primal=100.0, dual=80.0, gap_pct=20.0,
                        wall_time_s=10.0, presolve_s=0.2, pdi=4.5,
                    )
                    cand[name] = self._mk(
                        name, status="TIME_LIMIT", primal=100.0, dual=80.0,
                        gap_pct=max(0.1, 20.0 + gap_d), wall_time_s=10.0,
                        presolve_s=max(0.01, 0.2 + pre_delta), pdi=max(0.0, 4.5 + pdi_d),
                    )

            for metric in ("pdi", "sgm_time"):
                rep = gate.replay_sequential_batches(
                    base,
                    cand,
                    order,
                    batch_sizes=(24, 48),
                    n_boot=400,
                    boot_seed=5000 + trial,
                    primary_metric=metric,
                )
                if rep["verdict"] == "ACCEPT":
                    false_accepts[metric] += 1

        for metric, count in false_accepts.items():
            rate = count / n_trials
            self.assertLess(
                rate,
                0.05,
                f"A/A false-accept rate for primary_metric={metric} was {count}/{n_trials} ({rate:.1%}), expected < 5%",
            )
            self.assertLessEqual(
                count,
                8,
                f"A/A false-accept count for primary_metric={metric} was {count}/{n_trials}, expected <= 8",
            )


class TestLedgerProvenanceAndHygiene(unittest.TestCase):
    @staticmethod
    def _mk(
        instance: str,
        solver: str = "edt-solver",
        *,
        status: str = "TIME_LIMIT",
        primal: float | None = 100.0,
        dual: float | None = 80.0,
        gap_pct: float | None = 20.0,
        nodes: int | None = 50,
        lp_iters: int | None = None,
        wall_time_s: float = 10.0,
        presolve_s: float | None = 0.2,
        pdi: float | None = 5.0,
        presolved_rows: int | None = None,
        presolved_cols: int | None = None,
        presolved_nnz: int | None = None,
        root_lp_bound: float | None = None,
        root_bound_after_cuts: float | None = None,
        failed: bool = False,
    ) -> bench.RunResult:
        return bench.RunResult(
            instance=instance,
            solver=solver,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=gap_pct,
            nodes=nodes,
            lp_iters=lp_iters,
            wall_time_s=wall_time_s,
            check_ok=not failed,
            solchecker_ok=True if (primal is not None and not failed) else (False if failed else None),
            solu_ok=not failed,
            errors=["synthetic failure"] if failed else [],
            presolve_s=presolve_s,
            primal_dual_integral=pdi,
            presolved_rows=presolved_rows,
            presolved_cols=presolved_cols,
            presolved_nnz=presolved_nnz,
            root_lp_bound=root_lp_bound,
            root_bound_after_cuts=root_bound_after_cuts,
        )

    def test_bench_persists_ledger_and_provenance_on_candidate_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_fail_ledger_") as td:
            root = Path(td)
            inst = root / "bad_inst.mps"
            inst.write_text("NAME bad_inst\nENDATA\n", encoding="utf-8")
            solver_bin = root / "solver_cand"
            solver_bin.write_bytes(b"candidate-binary-v1")
            out_csv = root / "tier1_fail.csv"

            def fake_eval_one(
                mps, sname, time_limit, seed, solu_map, check_rep, *, solver_bin=None, **_kwargs
            ):
                return self._mk("bad_inst", solver=sname, status="INFEASIBLE", primal=None, dual=None, gap_pct=None, failed=True)

            with (
                mock.patch.object(bench, "fetch_tier", return_value=[inst]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "solver_version", return_value="solver-test"),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver"],
                    time_limit=5.0,
                    jobs=3,
                    seed=42,
                    check_repeatability=False,
                    out_csv=out_csv,
                    solver_bin=solver_bin,
                    allow_missing_solchecker=True,
                )

            self.assertEqual(rc, 1)
            ledger = root / "results" / "experiments.jsonl"
            self.assertTrue(ledger.exists())
            lines = ledger.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["tool"], "bench")
            self.assertEqual(rec["exit_code"], 1)
            self.assertEqual(rec["failures"], 1)
            self.assertEqual(rec["binary_sha256"], bench.file_sha256(solver_bin))
            self.assertIsInstance(rec["git_commit"], str)
            self.assertIsInstance(rec["git_dirty"], bool)
            self.assertEqual(rec["jobs"], 3)
            self.assertEqual(rec["disable"], [])
            self.assertIsNone(rec["node_limit"])
            self.assertIsNone(rec["lp_iteration_limit"])
            self.assertIsInstance(rec["solchecker_enabled"], bool)

            meta_path = bench.meta_path_for_csv(out_csv)
            self.assertTrue(meta_path.exists())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["binary_sha256"], bench.file_sha256(solver_bin))
            self.assertEqual(meta["time_limit_s"], 5.0)
            self.assertEqual(meta["seed"], 42)
            self.assertEqual(meta["jobs"], 3)
            self.assertEqual(meta["disable"], [])
            self.assertFalse(meta["deterministic"])

    def test_bench_missing_solchecker_fails_unless_opted_out(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_no_sc_") as td:
            root = Path(td)
            inst = root / "m.mps"
            inst.write_text("NAME m\nENDATA\n", encoding="utf-8")
            missing_sc = root / "nonexistent_solchecker"

            def fake_eval_one(mps, sname, time_limit, seed, solu_map, check_rep, **_kwargs):
                return self._mk("m", solver=sname, status="OPTIMAL", primal=1.0, dual=1.0, gap_pct=0.0)

            err_buf = io.StringIO()
            with (
                mock.patch.object(bench, "SOLCHECKER_BIN", missing_sc),
                mock.patch.object(bench, "fetch_tier", return_value=[inst]),
                mock.patch.object(bench, "eval_one", side_effect=fake_eval_one),
                mock.patch.object(bench, "solver_version", return_value="test"),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stderr(err_buf),
                redirect_stdout(io.StringIO()),
            ):
                rc_fail = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                )
                rc_ok = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    allow_missing_solchecker=True,
                )

            self.assertNotEqual(rc_fail, 0)
            self.assertIn("build-solchecker", err_buf.getvalue())
            self.assertIn("--allow-missing-solchecker", err_buf.getvalue())
            self.assertEqual(rc_ok, 0)

    def test_bench_resume_guard_rejects_mismatch_and_legacy_unless_forced(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_resume_guard_") as td:
            root = Path(td)
            inst = root / "m.mps"
            inst.write_text("NAME m\nENDATA\n", encoding="utf-8")
            bin_v1 = root / "solver_v1"
            bin_v2 = root / "solver_v2"
            bin_v1.write_bytes(b"v1")
            bin_v2.write_bytes(b"v2")
            csv_path = root / "run.csv"
            bench.write_results_csv_atomic(
                csv_path,
                [self._mk("m", solver="edt-solver", status="OPTIMAL", primal=1.0, dual=1.0, gap_pct=0.0)],
            )

            with (
                mock.patch.object(bench, "fetch_tier", return_value=[inst]),
                mock.patch.object(bench, "solver_version", return_value="test"),
                mock.patch.object(bench, "BENCH_DIR", root),
            ):
                err_legacy = io.StringIO()
                with redirect_stderr(err_legacy):
                    rc_legacy = bench.run_benchmark(
                        tier=1,
                        solvers=["edt-solver"],
                        time_limit=5.0,
                        jobs=1,
                        seed=42,
                        check_repeatability=False,
                        resume_csv=csv_path,
                        solver_bin=bin_v1,
                        allow_missing_solchecker=True,
                    )
                self.assertNotEqual(rc_legacy, 0)
                self.assertIn("missing provenance sidecar", err_legacy.getvalue())

                bench.write_run_metadata_atomic(
                    csv_path,
                    bench.build_run_metadata(solver_bin=bin_v1, time_limit_s=5.0, seed=42, jobs=1),
                )
                err_bin = io.StringIO()
                with redirect_stderr(err_bin):
                    rc_bin = bench.run_benchmark(
                        tier=1,
                        solvers=["edt-solver"],
                        time_limit=5.0,
                        jobs=1,
                        seed=42,
                        check_repeatability=False,
                        resume_csv=csv_path,
                        solver_bin=bin_v2,
                        allow_missing_solchecker=True,
                    )
                self.assertNotEqual(rc_bin, 0)
                self.assertIn("binary_sha256", err_bin.getvalue())

                with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                    rc_forced = bench.run_benchmark(
                        tier=1,
                        solvers=["edt-solver"],
                        time_limit=5.0,
                        jobs=1,
                        seed=42,
                        check_repeatability=False,
                        resume_csv=csv_path,
                        solver_bin=bin_v2,
                        force_resume=True,
                        allow_missing_solchecker=True,
                    )
                self.assertEqual(rc_forced, 0)

    def test_gate_stage1_stage2_anchor_write_ledger_and_meta(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_ledger_") as td:
            root = Path(td)
            base_bin = root / "solver_base"
            cand_bin = root / "solver_cand"
            bad_bin = root / "solver_bad"
            base_bin.write_bytes(b"base-bytes")
            cand_bin.write_bytes(b"cand-bytes")
            bad_bin.write_bytes(b"bad-bytes")
            names = ["i0", "i1", "i2", "i3"]
            order_path = root / "order.json"
            order_path.write_text(
                json.dumps({"order_240": names, "stage1_48": names, "anchor_60": names, "lp_stuck_56": []}),
                encoding="utf-8",
            )
            fake_mps = {n: root / f"{n}.mps" for n in names}

            s1_base_csv = root / "s1_base.csv"
            s1_cand_csv = root / "s1_cand.csv"
            s1_bad_csv = root / "s1_bad.csv"
            s2_cand_csv = root / "s2_cand.csv"
            s2_base_csv = root / "s2_base.csv"
            anc_csv = root / "anchor.csv"

            def fake_eval(mps: Path, binary: Path, **kwargs):
                inst = mps.stem
                if binary.resolve() == bad_bin.resolve():
                    return self._mk(inst, status="INFEASIBLE", primal=None, dual=None, gap_pct=None, failed=True)
                is_cand = binary.resolve() == cand_bin.resolve()
                return self._mk(
                    inst,
                    status="TIME_LIMIT",
                    primal=100.0,
                    dual=90.0,
                    gap_pct=5.0 if is_cand else 10.0,
                    pdi=3.0 if is_cand else 5.0,
                    presolve_s=0.1,
                )

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value=fake_mps),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                rc1_b = gate.main([
                    "stage1", "--n", "4", "--jobs", "1",
                    "--solver-bin", str(base_bin),
                    "--out", str(s1_base_csv),
                    "--save-baseline",
                    "--order-json", str(order_path),
                ])
                rc1_c = gate.main([
                    "stage1", "--n", "4", "--jobs", "1",
                    "--solver-bin", str(cand_bin),
                    "--baseline-csv", str(s1_base_csv),
                    "--out", str(s1_cand_csv),
                    "--order-json", str(order_path),
                ])
                rc1_bad = gate.main([
                    "stage1", "--n", "4", "--jobs", "1",
                    "--solver-bin", str(bad_bin),
                    "--baseline-csv", str(s1_base_csv),
                    "--out", str(s1_bad_csv),
                    "--order-json", str(order_path),
                ])
                rc2 = gate.main([
                    "stage2", "--batches", "4", "--jobs", "1",
                    "--baseline-bin", str(base_bin),
                    "--baseline-out", str(s2_base_csv),
                    "--solver-bin", str(cand_bin),
                    "--out", str(s2_cand_csv),
                    "--order-json", str(order_path),
                ])
                rc_anc = gate.main([
                    "anchor", "--n", "2", "--seeds", "42,43", "--jobs", "1",
                    "--solver-bin", str(cand_bin),
                    "--out", str(anc_csv),
                    "--order-json", str(order_path),
                ])

            self.assertEqual(rc1_b, 0)
            self.assertEqual(rc1_c, 0)
            self.assertEqual(rc1_bad, 1)
            self.assertEqual(rc2, 0)
            self.assertEqual(rc_anc, 0)

            for p in (s1_base_csv, s1_cand_csv, s1_bad_csv, s2_base_csv, s2_cand_csv, anc_csv):
                self.assertTrue(bench.meta_path_for_csv(p).exists(), f"missing meta for {p}")

            ledger = root / "results" / "experiments.jsonl"
            entries = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").strip().splitlines()]
            self.assertEqual([e["stage"] for e in entries], ["stage1", "stage1", "stage1", "stage2", "anchor"])
            for e in entries:
                self.assertEqual(e["tool"], "gate")
                self.assertIsInstance(e["git_commit"], str)
                self.assertIsInstance(e["git_dirty"], bool)
                self.assertIn("limits", e)
                self.assertEqual(e["jobs"], 1)

            self.assertEqual(entries[1]["baseline_sha256"], bench.file_sha256(base_bin))
            self.assertEqual(entries[1]["candidate_sha256"], bench.file_sha256(cand_bin))
            self.assertEqual(entries[1]["limits"]["lp_iteration_limit"], gate.STAGE1_DEFAULT_LP_ITERATION_LIMIT)
            self.assertEqual(entries[2]["verdict"], "REJECT")
            self.assertEqual(entries[2]["exit_code"], 1)
            self.assertEqual(entries[2]["candidate_sha256"], bench.file_sha256(bad_bin))
            self.assertEqual(entries[3]["verdict"], "ACCEPT")
            self.assertEqual(entries[3]["baseline_sha256"], bench.file_sha256(base_bin))
            self.assertEqual(entries[3]["candidate_sha256"], bench.file_sha256(cand_bin))
            self.assertEqual(entries[4]["verdict"], "PASS")
            self.assertEqual(entries[4]["limits"]["seeds"], [42, 43])

    def test_gate_stage2_resume_guard_rejects_mismatches_and_allows_matching_or_force(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_resume_guard_") as td:
            root = Path(td)
            base_bin = root / "solver_base"
            cand_v1 = root / "solver_cand_v1"
            cand_v2 = root / "solver_cand_v2"
            base_bin.write_bytes(b"base-bin")
            cand_v1.write_bytes(b"cand-v1")
            cand_v2.write_bytes(b"cand-v2")
            names = ["i0", "i1", "i2", "i3"]
            order_path = root / "order.json"
            order_path.write_text(
                json.dumps({"order_240": names, "anchor_60": names}),
                encoding="utf-8",
            )
            fake_mps = {n: root / f"{n}.mps" for n in names}

            base_csv = root / "base.csv"
            cand_csv = root / "cand.csv"
            bench.write_results_csv_atomic(base_csv, [self._mk(n, pdi=5.0, gap_pct=10.0) for n in names])
            bench.write_results_csv_atomic(cand_csv, [self._mk("i0", pdi=3.0, gap_pct=5.0)])
            bench.write_run_metadata_atomic(
                cand_csv,
                bench.build_run_metadata(
                    solver_bin=cand_v1,
                    time_limit_s=10.0,
                    seed=42,
                    jobs=1,
                    disable="cmir",
                    deterministic=False,
                ),
            )

            eval_calls: list[str] = []

            def fake_eval(mps: Path, binary: Path, **kwargs):
                eval_calls.append(mps.stem)
                return self._mk(mps.stem, pdi=3.0, gap_pct=5.0)

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value=fake_mps),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
            ):
                err1 = io.StringIO()
                with redirect_stderr(err1):
                    rc1 = gate.main([
                        "stage2", "--batches", "4", "--jobs", "1",
                        "--baseline-csv", str(base_csv),
                        "--solver-bin", str(cand_v2),
                        "--disable", "cmir",
                        "--out", str(cand_csv),
                        "--order-json", str(order_path),
                    ])
                self.assertNotEqual(rc1, 0)
                self.assertIn("binary_sha256", err1.getvalue())
                self.assertEqual(eval_calls, [])

                err2 = io.StringIO()
                with redirect_stderr(err2):
                    rc2 = gate.main([
                        "stage2", "--batches", "4", "--jobs", "1", "--time-limit", "20",
                        "--baseline-csv", str(base_csv),
                        "--solver-bin", str(cand_v1),
                        "--disable", "cmir",
                        "--out", str(cand_csv),
                        "--order-json", str(order_path),
                    ])
                self.assertNotEqual(rc2, 0)
                self.assertIn("time_limit_s", err2.getvalue())

                err3 = io.StringIO()
                with redirect_stderr(err3):
                    rc3 = gate.main([
                        "stage2", "--batches", "4", "--jobs", "1",
                        "--baseline-csv", str(base_csv),
                        "--solver-bin", str(cand_v1),
                        "--out", str(cand_csv),
                        "--order-json", str(order_path),
                    ])
                self.assertNotEqual(rc3, 0)
                self.assertIn("disable", err3.getvalue())

                with redirect_stdout(io.StringIO()):
                    rc4 = gate.main([
                        "stage2", "--batches", "4", "--jobs", "1",
                        "--baseline-csv", str(base_csv),
                        "--solver-bin", str(cand_v1),
                        "--disable", "cmir",
                        "--out", str(cand_csv),
                        "--order-json", str(order_path),
                    ])
                self.assertEqual(rc4, 0)
                self.assertEqual(set(eval_calls), {"i1", "i2", "i3"})

                with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                    rc5 = gate.main([
                        "stage2", "--batches", "4", "--jobs", "1",
                        "--baseline-csv", str(base_csv),
                        "--solver-bin", str(cand_v2),
                        "--disable", "cmir",
                        "--force-resume",
                        "--out", str(cand_csv),
                        "--order-json", str(order_path),
                    ])
                self.assertEqual(rc5, 0)

                out_inter_base = root / "inter_base.csv"
                out_inter_cand = root / "inter_cand.csv"
                bench.write_results_csv_atomic(out_inter_base, [self._mk("i0", pdi=5.0, gap_pct=10.0)])
                err6 = io.StringIO()
                with redirect_stderr(err6):
                    rc6 = gate.main([
                        "stage2", "--batches", "4", "--jobs", "1",
                        "--baseline-bin", str(base_bin),
                        "--baseline-out", str(out_inter_base),
                        "--solver-bin", str(cand_v1),
                        "--out", str(out_inter_cand),
                        "--order-json", str(order_path),
                    ])
                self.assertNotEqual(rc6, 0)
                self.assertIn("missing provenance sidecar", err6.getvalue())

                anc_csv = root / "anchor_resume.csv"
                gate.write_anchor_csv_atomic(anc_csv, [(42, self._mk("i0"))])
                bench.write_run_metadata_atomic(
                    anc_csv,
                    bench.build_run_metadata(solver_bin=cand_v1, time_limit_s=30.0, seed=[42, 43], jobs=1),
                )
                err7 = io.StringIO()
                with redirect_stderr(err7):
                    rc7 = gate.main([
                        "anchor", "--n", "2", "--seeds", "42,43", "--jobs", "1",
                        "--resume",
                        "--solver-bin", str(cand_v2),
                        "--out", str(anc_csv),
                        "--order-json", str(order_path),
                    ])
                self.assertNotEqual(rc7, 0)
                self.assertIn("binary_sha256", err7.getvalue())

    def test_ablate_and_gate_share_stage1_lp_iteration_budget(self) -> None:
        import inspect

        self.assertEqual(gate.STAGE1_DEFAULT_LP_ITERATION_LIMIT, 15000)
        sig = inspect.signature(gate.run_stage1_instances)
        self.assertEqual(
            sig.parameters["lp_iteration_limit"].default,
            gate.STAGE1_DEFAULT_LP_ITERATION_LIMIT,
        )

        seen_limits: list[int] = []

        def fake_stage1(names, solver_bin, **kwargs):
            seen_limits.append(kwargs["lp_iteration_limit"])
            return [self._mk(n) for n in names]

        with (
            mock.patch.object(gate, "run_stage1_instances", side_effect=fake_stage1),
            redirect_stdout(io.StringIO()),
        ):
            rc = ablate.main(["--fast-gate", "--n", "2", "--components", "cmir"])
        self.assertEqual(rc, 0)
        self.assertEqual(
            seen_limits,
            [gate.STAGE1_DEFAULT_LP_ITERATION_LIMIT, gate.STAGE1_DEFAULT_LP_ITERATION_LIMIT],
        )


class TestTier0FuzzCli(unittest.TestCase):
    def test_resolve_seed_and_dir_scoping(self) -> None:
        self.assertEqual(bench.resolve_tier0_fuzz_seed(None), 2026)
        self.assertEqual(bench.resolve_tier0_fuzz_seed(2026), 2026)
        self.assertEqual(bench.resolve_tier0_fuzz_seed("987654"), 987654)
        rnd_seed = bench.resolve_tier0_fuzz_seed("random")
        self.assertIsInstance(rnd_seed, int)
        self.assertGreater(rnd_seed, 0)
        with self.assertRaises(ValueError):
            bench.resolve_tier0_fuzz_seed("not-a-seed")
        with self.assertRaises(ValueError):
            bench.resolve_tier0_fuzz_seed(True)

        base = Path("/tmp/tier0_fuzz")
        self.assertEqual(bench.tier0_fuzz_dir(base, count=16, seed=2026), base)
        self.assertEqual(bench.tier0_fuzz_dir(base, count=16, seed=999), base / "seed_999_n16")
        self.assertEqual(bench.tier0_fuzz_dir(base, count=8, seed=2026), base / "seed_2026_n8")
        self.assertEqual(bench.tier0_fuzz_dir(base, count=20, seed=987654), base / "seed_987654_n20")

    def test_distinct_deterministic_instances_per_seed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1 = bench.tier0_fuzz_dir(root, count=6, seed=111)
            d2 = bench.tier0_fuzz_dir(root, count=6, seed=222)
            d1_repeat = root / "repeat_111"
            p1 = bench.generate_tier0_random_milps(d1, count=6, seed=111)
            p2 = bench.generate_tier0_random_milps(d2, count=6, seed=222)
            p1_rep = bench.generate_tier0_random_milps(d1_repeat, count=6, seed=111)

            self.assertEqual(len(p1), 6)
            self.assertEqual(len(p2), 6)
            self.assertEqual([p.read_text() for p in p1], [p.read_text() for p in p1_rep])
            self.assertNotEqual([p.read_text() for p in p1], [p.read_text() for p in p2])
            self.assertEqual(bench.generate_tier0_random_milps(root / "empty", count=0, seed=111), [])

            def_dir = bench.tier0_fuzz_dir(root, count=16, seed=2026)
            self.assertEqual(def_dir, root)
            p_def = bench.generate_tier0_random_milps(def_dir, count=16, seed=2026)
            self.assertEqual(len(p_def), 16)
            self.assertTrue(all(p.parent == root for p in p_def))

    def test_fuzz_mps_coverage_and_no_up_after_fr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = bench.generate_tier0_random_milps(Path(td), count=16, seed=2026)
            seen = {
                "E_row": False,
                "RANGES": False,
                "MAX": False,
                "MI": False,
                "LO": False,
                "FR": False,
                "neg_bound": False,
                "nameless_2tok": False,
                "nameless_3tok": False,
            }
            for p in paths:
                section = ""
                fr_vars: set[str] = set()
                for raw in p.read_text(encoding="utf-8").splitlines():
                    stripped = raw.strip()
                    if not stripped or raw.startswith("*"):
                        continue
                    if not raw[0].isspace():
                        section = stripped.split()[0]
                        if section == "RANGES":
                            seen["RANGES"] = True
                        continue
                    toks = stripped.split()
                    if section == "OBJSENSE" and toks[0] == "MAX":
                        seen["MAX"] = True
                    elif section == "ROWS" and toks[0] == "E":
                        seen["E_row"] = True
                    elif section == "BOUNDS":
                        btype = toks[0]
                        if btype == "MI":
                            seen["MI"] = True
                        elif btype == "LO":
                            seen["LO"] = True
                        elif btype == "FR":
                            seen["FR"] = True
                        if btype in ("FR", "MI", "PL", "BV"):
                            if len(toks) == 2:
                                seen["nameless_2tok"] = True
                                vname = toks[1]
                            else:
                                vname = toks[2]
                            if btype == "FR":
                                fr_vars.add(vname)
                        else:
                            if len(toks) == 3:
                                seen["nameless_3tok"] = True
                                vname, val_s = toks[1], toks[2]
                            else:
                                vname, val_s = toks[2], toks[3]
                            if float(val_s) < 0.0:
                                seen["neg_bound"] = True
                            if btype in ("UP", "UI"):
                                self.assertNotIn(
                                    vname,
                                    fr_vars,
                                    f"{p.name}: emitted {btype} after FR for {vname}",
                                )
            for key, present in seen.items():
                self.assertTrue(present, f"Tier 0 fuzz suite missing coverage for {key}")

    def test_run_benchmark_fuzz_only_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "edt-solver"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_solchecker = root / "solchecker"
            fake_solchecker.write_text("#!/bin/sh\n", encoding="utf-8")
            out_csv = root / "out.csv"

            seen_paths: list[Path] = []

            def fake_run_one(mps_path: Path, solver_name: str, *_args, **_kwargs) -> bench.RunResult:
                seen_paths.append(mps_path)
                return bench.RunResult(
                    instance=bench.instance_name(mps_path),
                    solver=solver_name,
                    status="OPTIMAL",
                    primal=0.0,
                    dual=0.0,
                    gap_pct=0.0,
                    nodes=1,
                    wall_time_s=0.01,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                )

            with (
                mock.patch.object(bench, "BENCH_DIR", root / "bench"),
                mock.patch.object(bench, "SOLCHECKER_BIN", fake_solchecker),
                mock.patch.object(bench, "eval_one", side_effect=fake_run_one),
                mock.patch.object(bench, "solver_version", return_value="test"),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc_bad_tier = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver"],
                    time_limit=1.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    out_csv=out_csv,
                    solver_bin=fake_bin,
                    fuzz_only=True,
                )
                self.assertEqual(rc_bad_tier, 2)

                rc_bad_cnt = bench.run_benchmark(
                    tier=0,
                    solvers=["edt-solver"],
                    time_limit=1.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    out_csv=out_csv,
                    solver_bin=fake_bin,
                    fuzz_count=-1,
                )
                self.assertEqual(rc_bad_cnt, 2)

                rc_ok = bench.run_benchmark(
                    tier=0,
                    solvers=["edt-solver"],
                    time_limit=1.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    out_csv=out_csv,
                    solver_bin=fake_bin,
                    fuzz_count=4,
                    fuzz_seed="987654",
                    fuzz_only=True,
                )
                self.assertEqual(rc_ok, 0)

            self.assertEqual(len(seen_paths), 4)
            expected_dir = root / "bench" / "cache" / "tier0_fuzz" / "seed_987654_n4"
            self.assertTrue(all(p.parent == expected_dir for p in seen_paths))
            meta = json.loads(bench.meta_path_for_csv(out_csv).read_text(encoding="utf-8"))
            self.assertEqual(meta["fuzz_count"], 4)
            self.assertEqual(meta["fuzz_seed"], 987654)
            self.assertTrue(meta["fuzz_only"])

    def test_run_highs_stops_after_primal_columns_on_lp_solution(self) -> None:
        raw_text = (
            "Model status\nOptimal\n\n"
            "# Primal solution values\nFeasible\nObjective -5\n# Columns 1\nx 5\n# Rows 1\nc1 5\n\n"
            "# Dual solution values\nFeasible\n# Columns 1\nx 0\n# Rows 1\nc1 -1\n\n"
            "# Basis\nHiGHS_basis_file v2\nValid\n# Columns 1\nx 1\n# Rows 1\nc1 2\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mps = root / "lp.mps"
            mps.write_text("NAME lp\nENDATA\n", encoding="utf-8")

            def fake_measured(cmd, **_kwargs):
                for i, arg in enumerate(cmd):
                    if arg == "--solution_file" and i + 1 < len(cmd):
                        Path(cmd[i + 1]).write_text(raw_text, encoding="utf-8")
                return bench.MeasuredProcessResult(
                    returncode=0,
                    stdout="",
                    stderr="",
                    wall_time_s=0.05,
                    cpu_time_s=0.04,
                    peak_rss_mb=10.0,
                    timed_out=False,
                    signal_name=None,
                )

            with (
                mock.patch.object(bench.shutil, "which", return_value="/usr/bin/highs"),
                mock.patch.object(bench, "run_subprocess_measured", side_effect=fake_measured),
            ):
                res, sol_path = bench.run_highs(mps, 5.0, 42, root)

            self.assertEqual(res["status"], "OPTIMAL")
            self.assertEqual(res["primal"], -5.0)
            self.assertIsNotNone(sol_path)
            assert sol_path is not None
            sol_text = sol_path.read_text(encoding="utf-8")
            self.assertIn("x 5.000000000000000e+00", sol_text)
            self.assertNotIn("x 1.000000000000000e+00", sol_text)

    def test_legacy_solver_name_csv_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "legacy_baseline.csv"
            legacy_rows = [
                bench.RunResult(
                    instance="inst1",
                    solver="solver",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=5,
                    wall_time_s=0.4,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                ),
                bench.RunResult(
                    instance="inst1",
                    solver="highs",
                    status="OPTIMAL",
                    primal=10.0,
                    dual=10.0,
                    gap_pct=0.0,
                    nodes=2,
                    wall_time_s=0.2,
                    check_ok=True,
                    solchecker_ok=True,
                    solu_ok=True,
                    errors=[],
                ),
            ]
            bench.write_results_csv_atomic(csv_path, legacy_rows)

            loaded_gate = gate.load_solver_results_csv(csv_path)
            self.assertEqual(set(loaded_gate.keys()), {"inst1"})
            self.assertEqual(loaded_gate["inst1"].solver, "solver")

            loaded_oracle = oracle_ablation.load_config_map(csv_path)
            self.assertEqual(set(loaded_oracle.keys()), {"inst1"})

            md, summ = e2e_diff.format_report("legacy.csv", legacy_rows, time_limit=10.0)
            self.assertIn("solver_vs_highs", summ["paired_coverage"])
            self.assertIn("`solver` vs `highs`", md)


class TestPermutationGate(unittest.TestCase):
    SAMPLE_MPS = (
        "NAME          sample\n"
        "OBJSENSE\n"
        "  MIN\n"
        "OBJNAME\n"
        "  OBJ\n"
        "ROWS\n"
        " N  OBJ\n"
        " N  FREE2\n"
        " L  R1\n"
        " G  R2\n"
        " E  R3\n"
        " L  R4\n"
        "COLUMNS\n"
        "    C1        OBJ       1.0   R1        2.0\n"
        "    C1        R2        3.0\n"
        "\n"
        "    C2        OBJ       2.0   R3        1.0\n"
        "    M0001     'MARKER'                 'INTORG'\n"
        "    X1        OBJ       3.0   R1        1.0\n"
        "    X2        OBJ       4.0   R2        1.0\n"
        "    X3        OBJ       5.0   R4        1.0\n"
        "    M0002     'MARKER'                 'INTEND'\n"
        "    C3        OBJ       6.0   R4        2.0\n"
        "RHS\n"
        "    RHS1      R1       10.0   R2        2.0\n"
        "    RHS1      R3        4.0   R4        8.0\n"
        "RANGES\n"
        "    RNG1      R1        3.0\n"
        "BOUNDS\n"
        " UP BND1      X1        1.0\n"
        " UP BND1      X2        1.0\n"
        " UP BND1      X3        1.0\n"
        "ENDATA\n"
    )

    def _mk_res(
        self,
        inst: str,
        *,
        status: str = "TIME_LIMIT",
        pdi: float = 1.0,
        gap: float = 20.0,
        wall: float = 10.0,
        primal: float | None = 120.0,
        dual: float | None = 100.0,
        check_ok: bool = True,
    ) -> bench.RunResult:
        return bench.RunResult(
            instance=inst,
            solver=bench.RUST_SOLVER_NAME,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=0.0 if status == "OPTIMAL" else gap,
            nodes=10,
            wall_time_s=wall,
            check_ok=check_ok,
            solchecker_ok=True if check_ok else False,
            solu_ok=True,
            errors=[] if check_ok else ["check failed"],
            lp_iters=100,
            presolve_s=0.1,
            primal_dual_integral=pdi,
        )

    def test_mps_permute_preserves_semantics_and_rejects_invalid(self) -> None:
        p0 = mps_permute.permute_mps_text(self.SAMPLE_MPS, 0)
        self.assertEqual(p0.text, self.SAMPLE_MPS)
        self.assertEqual(p0.orig_sha256, p0.input_sha256)
        self.assertEqual(p0.num_rows_shuffled, 0)

        p17a = mps_permute.permute_mps_text(self.SAMPLE_MPS, 17)
        p17b = mps_permute.permute_mps_text(self.SAMPLE_MPS, 17)
        p29 = mps_permute.permute_mps_text(self.SAMPLE_MPS, 29)
        self.assertEqual(p17a.text, p17b.text)
        self.assertEqual(p17a.input_sha256, p17b.input_sha256)
        self.assertNotEqual(p17a.input_sha256, p0.input_sha256)
        self.assertNotEqual(p17a.input_sha256, p29.input_sha256)
        self.assertEqual(p17a.num_rows_shuffled, 4)
        self.assertEqual(p17a.num_col_groups_shuffled, 6)

        lines = p17a.text.splitlines()
        r_idx = lines.index("ROWS")
        self.assertEqual(lines[r_idx + 1].strip(), "N  OBJ")
        self.assertEqual(lines[r_idx + 2].strip(), "N  FREE2")

        c1_lines = [ln for ln in lines if ln.strip().startswith("C1 ")]
        self.assertEqual(len(c1_lines), 2)
        self.assertIn("OBJ", c1_lines[0])
        self.assertIn("R2", c1_lines[1])

        int_start = next(i for i, ln in enumerate(lines) if "'INTORG'" in ln)
        int_end = next(i for i, ln in enumerate(lines) if "'INTEND'" in ln)
        int_cols = {ln.split()[0] for ln in lines[int_start + 1 : int_end]}
        self.assertEqual(int_cols, {"X1", "X2", "X3"})

        self.assertIn("RANGES", lines)
        self.assertIn("BOUNDS", lines)
        self.assertIn("OBJSENSE", lines)
        self.assertIn("OBJNAME", lines)

        with self.assertRaises(ValueError):
            mps_permute.permute_mps_text(self.SAMPLE_MPS, -1)

        bad_section = self.SAMPLE_MPS.replace("ENDATA\n", "SOS\nENDATA\n")
        with self.assertRaises(ValueError):
            mps_permute.permute_mps_text(bad_section, 17)

        split_col = self.SAMPLE_MPS.replace(
            "    C3        OBJ       6.0   R4        2.0\n",
            "    C1        R4        1.0\n",
        )
        with self.assertRaises(ValueError):
            mps_permute.permute_mps_text(split_col, 17)

    def test_permuted_batch_aggregates_within_model_before_bootstrap(self) -> None:
        models = [f"m{i}" for i in range(16)]
        orders = [0, 17, 29]
        base: dict[tuple[str, int], bench.RunResult] = {}
        cand_order_fragile: dict[tuple[str, int], bench.RunResult] = {}
        cand_consistent: dict[tuple[str, int], bench.RunResult] = {}

        for m in models:
            for oid in orders:
                base[(m, oid)] = self._mk_res(m, pdi=1.00, gap=20.0)
                if oid == 0:
                    cand_order_fragile[(m, oid)] = self._mk_res(m, pdi=0.70, gap=14.0)
                elif oid == 17:
                    cand_order_fragile[(m, oid)] = self._mk_res(m, pdi=1.18, gap=24.0)
                else:
                    cand_order_fragile[(m, oid)] = self._mk_res(m, pdi=1.12, gap=22.0)
                cand_consistent[(m, oid)] = self._mk_res(m, pdi=0.84, gap=16.0)

        rep_fragile = gate.evaluate_stage2_permuted_batch(
            base,
            cand_order_fragile,
            models,
            orders,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
        )
        self.assertEqual(rep_fragile["n_paired"], len(models))
        self.assertEqual(rep_fragile["n_order_pairs"], len(models) * len(orders))
        self.assertEqual(rep_fragile["ci_pdi"]["n"], len(models))
        self.assertEqual(rep_fragile["verdict"], "REJECT_NEUTRAL")
        self.assertLess(rep_fragile["per_order"][0]["mean_delta_pdi"], 0.0)
        self.assertGreater(rep_fragile["per_order"][17]["mean_delta_pdi"], 0.0)

        rep_good = gate.evaluate_stage2_permuted_batch(
            base,
            cand_consistent,
            models,
            orders,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
        )
        self.assertEqual(rep_good["verdict"], "ACCEPT")
        self.assertEqual(rep_good["ci_pdi"]["n"], len(models))

        cand_fail = dict(cand_consistent)
        cand_fail[(models[0], 29)] = self._mk_res(models[0], pdi=0.84, check_ok=False)
        rep_fail = gate.evaluate_stage2_permuted_batch(
            base,
            cand_fail,
            models,
            orders,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
        )
        self.assertEqual(rep_fail["verdict"], "EARLY_REJECT")
        self.assertEqual(rep_fail["candidate_failures"], 1)

        single_base = {m: base[(m, 0)] for m in models}
        single_cand = {m: cand_consistent[(m, 0)] for m in models}
        rep_single = gate.evaluate_stage2_batch(
            single_base,
            single_cand,
            models,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
        )
        rep_perm_zero = gate.evaluate_stage2_permuted_batch(
            base,
            cand_consistent,
            models,
            [0],
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
        )
        self.assertEqual(rep_single["verdict"], rep_perm_zero["verdict"])
        self.assertEqual(rep_single["ci_pdi"], rep_perm_zero["ci_pdi"])
        self.assertEqual(rep_single["ci_sgm_ratio"], rep_perm_zero["ci_sgm_ratio"])

    def test_select_hard_long_panel_filters_strata(self) -> None:
        order_data = {
            "order_240": ["f1", "r1", "lp1", "h1", "h2", "f2", "r2"],
            "instance_metadata": {
                "f1": {"stratum": "fast_solvable"},
                "r1": {"stratum": "rival_solvable"},
                "lp1": {"stratum": "root_lp_stuck"},
                "h1": {"stratum": "hard_tree"},
                "h2": {"stratum": "hard_tree"},
                "f2": {"stratum": "fast_solvable"},
                "r2": {"stratum": "rival_solvable"},
            },
        }
        self.assertEqual(gate.select_hard_long_panel(order_data, n=3), ["r1", "h1", "h2"])

    def test_stage2_permuted_interleaved_verifies_against_original_and_replays(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mps_a = root / "m0.mps"
            mps_b = root / "m1.mps"
            mps_a.write_text(self.SAMPLE_MPS, encoding="utf-8")
            mps_b.write_text(self.SAMPLE_MPS.replace("sample", "sample2"), encoding="utf-8")
            base_bin = root / "base_bin"
            cand_bin = root / "cand_bin"
            base_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            cand_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            order_path = root / "order.json"
            order_path.write_text(
                json.dumps(
                    {
                        "order_240": ["m0", "m1"],
                        "stage1_48": ["m0", "m1"],
                        "anchor_60": ["m0", "m1"],
                        "lp_stuck_56": [],
                        "instance_metadata": {
                            "m0": {"stratum": "hard_tree"},
                            "m1": {"stratum": "rival_solvable"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_cand = root / "cand.csv"
            out_base = root / "base.csv"
            seen_verify: list[tuple[Path, Path, str | None]] = []

            def fake_eval(
                mps: Path,
                solver_bin: Path,
                *,
                verify_mps: Path | None = None,
                instance_override: str | None = None,
                **_kwargs,
            ) -> bench.RunResult:
                seen_verify.append((mps, verify_mps if verify_mps is not None else mps, instance_override))
                inst = instance_override or bench.instance_name(mps)
                is_cand = solver_bin.resolve() == cand_bin.resolve()
                return self._mk_res(inst, pdi=0.70 if is_cand else 1.00, gap=10.0 if is_cand else 20.0)

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"m0": mps_a, "m1": mps_b}),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_eval),
                mock.patch.object(gate, "_append_gate_ledger"),
                redirect_stdout(io.StringIO()),
            ):
                rc = gate.main(
                    [
                        "stage2",
                        "--batches",
                        "2",
                        "--orders",
                        "0,17",
                        "--jobs",
                        "1",
                        "--baseline-bin",
                        str(base_bin),
                        "--baseline-out",
                        str(out_base),
                        "--solver-bin",
                        str(cand_bin),
                        "--out",
                        str(out_cand),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_verify), 8)
            for inp, ver, inst_ov in seen_verify:
                self.assertIn(ver, {mps_a.resolve(), mps_b.resolve()})
                self.assertIn(inst_ov, {"m0", "m1"})
                if inp != ver:
                    self.assertIn(".order17.mps", inp.name)

            cand_map, cand_orders, cand_hashes = gate.load_permuted_results_csv(out_cand)
            self.assertEqual(cand_orders, [0, 17])
            self.assertEqual(len(cand_map), 4)
            self.assertNotEqual(cand_hashes[("m0", 0)], cand_hashes[("m0", 17)])

            cmp_json = root / "compare.json"
            with redirect_stdout(io.StringIO()):
                rc_cmp = gate.main(
                    [
                        "compare",
                        "--baseline-csv",
                        str(out_base),
                        "--candidate-csv",
                        str(out_cand),
                        "--order-json",
                        str(order_path),
                        "--batches",
                        "2",
                        "--json-out",
                        str(cmp_json),
                    ]
                )
            self.assertEqual(rc_cmp, 0)
            replay = json.loads(cmp_json.read_text(encoding="utf-8"))
            self.assertEqual(replay["verdict"], "ACCEPT")
            self.assertEqual(replay["orders"], [0, 17])

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad_resume = gate.main(
                    [
                        "stage2",
                        "--batches",
                        "2",
                        "--orders",
                        "0,17,29",
                        "--jobs",
                        "1",
                        "--baseline-bin",
                        str(base_bin),
                        "--baseline-out",
                        str(out_base),
                        "--solver-bin",
                        str(cand_bin),
                        "--out",
                        str(out_cand),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc_bad_resume, 2)
            self.assertIn("orders", err_buf.getvalue())

            single_base_csv = root / "single_base.csv"
            bench.write_results_csv_atomic(single_base_csv, [self._mk_res("m0"), self._mk_res("m1")])
            err_missing = io.StringIO()
            with redirect_stderr(err_missing):
                rc_missing = gate.main(
                    [
                        "stage2",
                        "--batches",
                        "2",
                        "--orders",
                        "0,17",
                        "--jobs",
                        "1",
                        "--baseline-csv",
                        str(single_base_csv),
                        "--solver-bin",
                        str(cand_bin),
                        "--out",
                        str(root / "cand_missing.csv"),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc_missing, 2)
            self.assertIn("missing requested orders", err_missing.getvalue())

            err_bad_ord = io.StringIO()
            with redirect_stderr(err_bad_ord):
                rc_bad_ord = gate.main(
                    [
                        "compare",
                        "--baseline-csv",
                        str(out_base),
                        "--candidate-csv",
                        str(out_cand),
                        "--order-json",
                        str(order_path),
                        "--orders",
                        "bad",
                    ]
                )
            self.assertEqual(rc_bad_ord, 2)

            anc_base = root / "anc_base.csv"
            anc_cand = root / "anc_cand.csv"
            out_anc_buf = io.StringIO()

            def fake_anchor_eval(mps: Path, solver_bin: Path, **kwargs) -> bench.RunResult:
                is_o17 = ".order17.mps" in mps.name
                inst = kwargs.get("instance_override") or bench.instance_name(mps)
                return self._mk_res(inst, pdi=1.20 if is_o17 else 1.00)

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"m0": mps_a}),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_anchor_eval),
                mock.patch.object(gate, "_append_gate_ledger"),
                redirect_stdout(io.StringIO()),
            ):
                rc_a1 = gate.main(
                    [
                        "anchor",
                        "--panel",
                        "hard_long",
                        "--n",
                        "1",
                        "--seeds",
                        "42",
                        "--orders",
                        "0,17",
                        "--jobs",
                        "1",
                        "--solver-bin",
                        str(base_bin),
                        "--out",
                        str(anc_base),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc_a1, 0)

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"m0": mps_a}),
                mock.patch.object(gate, "run_solver_eval", side_effect=fake_anchor_eval),
                mock.patch.object(gate, "_append_gate_ledger"),
                redirect_stdout(out_anc_buf),
            ):
                rc_a2 = gate.main(
                    [
                        "anchor",
                        "--panel",
                        "hard_long",
                        "--n",
                        "1",
                        "--seeds",
                        "42",
                        "--orders",
                        "0,17",
                        "--jobs",
                        "1",
                        "--solver-bin",
                        str(cand_bin),
                        "--baseline-csv",
                        str(anc_base),
                        "--out",
                        str(anc_cand),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc_a2, 0)
            anc_text = out_anc_buf.getvalue()
            self.assertIn("| **Mean ± Std** | 2 |", anc_text)
            self.assertIn("Feasible : 2.00 -> 2.00 (+0.00", anc_text)
            self.assertIn("Mean PDI : 1.1000 -> 1.1000 (+0.0000", anc_text)


class TestTelemetryHarnessAndSplitGate(unittest.TestCase):
    @staticmethod
    def _mk_res(
        instance: str,
        *,
        solver: str = "edt-solver",
        status: str = "OPTIMAL",
        primal: float | None = 50.0,
        dual: float | None = 50.0,
        gap_pct: float | None = 0.0,
        nodes: int | None = 25,
        lp_iters: int | None = 500,
        wall_time_s: float = 1.0,
        cpu_time_s: float | None = 1.0,
        pdi: float | None = 0.25,
        presolve_s: float | None = 0.05,
        presolved_rows: int | None = 20,
        presolved_cols: int | None = 30,
        presolved_nnz: int | None = 90,
        root_lp_bound: float | None = 45.0,
        root_bound_after_cuts: float | None = 48.0,
        sense: str = "min",
        raw_json_path: str | None = None,
        check_ok: bool = True,
        solu_ok: bool = True,
        errors: list[str] | None = None,
    ) -> bench.RunResult:
        return bench.RunResult(
            instance=instance,
            solver=solver,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=gap_pct,
            nodes=nodes,
            lp_iters=lp_iters,
            wall_time_s=wall_time_s,
            cpu_time_s=cpu_time_s,
            check_ok=check_ok,
            solchecker_ok=True if (primal is not None and check_ok) else None,
            solu_ok=solu_ok,
            errors=list(errors) if errors else [],
            presolve_s=presolve_s,
            primal_dual_integral=pdi,
            presolved_rows=presolved_rows,
            presolved_cols=presolved_cols,
            presolved_nnz=presolved_nnz,
            root_lp_bound=root_lp_bound,
            root_bound_after_cuts=root_bound_after_cuts,
            sense=sense,
            raw_json_path=raw_json_path,
        )

    @staticmethod
    def _write_exec_script(path: Path, body: str) -> None:
        path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def test_measured_subprocess_sigkill_watchdog_and_trace_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_measured_") as td:
            root = Path(td)

            cpu_res = bench.run_subprocess_measured(
                [sys.executable, "-c", "s = sum(i * i for i in range(250000)); print(s)"],
                timeout_s=10.0,
            )
            self.assertEqual(cpu_res.returncode, 0)
            self.assertFalse(cpu_res.timed_out)
            self.assertIsNone(cpu_res.signal_name)
            self.assertIsNotNone(cpu_res.cpu_time_s)
            assert cpu_res.cpu_time_s is not None
            self.assertGreater(cpu_res.cpu_time_s, 0.0)
            self.assertIsNotNone(cpu_res.peak_rss_mb)
            assert cpu_res.peak_rss_mb is not None
            self.assertGreater(cpu_res.peak_rss_mb, 0.0)

            mps = root / "killed.mps"
            mps.write_text("NAME killed\nROWS\n N  obj\nENDATA\n", encoding="utf-8")
            killer_bin = root / "fake_killed_solver"
            self._write_exec_script(
                killer_bin,
                """
import json, os, signal, sys
from pathlib import Path

args = sys.argv[1:]
if "--help" in args:
    print("Usage: solve [--trace-jsonl PATH] [--heartbeat-s SEC]")
    sys.exit(0)
trace_path = Path(args[args.index("--trace-jsonl") + 1])
events = [
    {"event": "start", "instance": "killed", "num_vars": 4, "num_rows": 2, "seed": 42},
    {"event": "root_bound", "dual_bound": 50.0, "elapsed_s": 0.2},
    {"event": "incumbent", "node": 1, "primal_bound": 100.0, "elapsed_s": 0.4},
    {"event": "heartbeat", "primal_bound": 100.0, "dual_bound": 75.0, "nodes": 42, "lp_iters": 1200, "work_units": 9000, "elapsed_s": 1.0},
]
with trace_path.open("w", encoding="utf-8") as f:
    for ev in events:
        f.write(json.dumps(ev) + "\\n")
    f.write('{"event": "heartbeat", "trunc')
    f.flush()
os.kill(os.getpid(), signal.SIGKILL)
""",
            )
            res, sol_path = bench.run_rust_solver(mps, 5.0, 42, root, solver_bin=killer_bin)
            self.assertIsNone(sol_path)
            self.assertEqual(res["status"], "KILLED")
            self.assertEqual(res["signal_name"], "SIGKILL")
            self.assertEqual(res["exit_code"], -9)
            self.assertIn("SIGKILL", res["error"])
            self.assertEqual(res["primal"], 100.0)
            self.assertEqual(res["dual"], 75.0)
            self.assertEqual(res["nodes"], 42)
            self.assertEqual(res["lp_iters"], 1200)
            self.assertEqual(res["work_units"], 9000)
            self.assertIsNotNone(res["primal_dual_integral"])
            trace_only = bench.recover_from_trace_jsonl(root / "solver.trace.jsonl")
            self.assertIsNotNone(trace_only)
            assert trace_only is not None
            self.assertAlmostEqual(trace_only["primal_dual_integral"], 0.7, places=6)
            self.assertGreaterEqual(res["primal_dual_integral"], 0.7)

            graceful_bin = root / "fake_graceful_solver"
            self._write_exec_script(
                graceful_bin,
                """
import json, signal, sys, time
from pathlib import Path

args = sys.argv[1:]
if "--help" in args:
    print("Usage: solve [--trace-jsonl PATH]")
    sys.exit(0)
json_path = Path(args[args.index("--json-out") + 1])

def on_term(_sig, _frame):
    json_path.write_text(json.dumps({
        "status": "INTERRUPTED",
        "primal_bound": 88.0,
        "dual_bound": 80.0,
        "nodes": 17,
        "wall_time_s": 0.2,
    }), encoding="utf-8")
    sys.exit(2)

signal.signal(signal.SIGTERM, on_term)
time.sleep(10.0)
""",
            )
            wd_dir = root / "wd_graceful"
            wd_dir.mkdir()
            g_res, _ = bench.run_rust_solver(
                mps, 5.0, 42, wd_dir, solver_bin=graceful_bin, watchdog_s=0.15
            )
            self.assertEqual(g_res["status"], "TIMEOUT")
            self.assertEqual(g_res["exit_code"], 2)
            self.assertIsNone(g_res["signal_name"])
            self.assertEqual(g_res["primal"], 88.0)
            self.assertEqual(g_res["dual"], 80.0)
            self.assertIn("watchdog timeout", g_res["error"])

            stubborn_proc = bench.run_subprocess_measured(
                [
                    sys.executable,
                    "-c",
                    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(10.0)",
                ],
                timeout_s=0.1,
                grace_s=0.15,
            )
            self.assertTrue(stubborn_proc.timed_out)
            self.assertEqual(stubborn_proc.signal_name, "SIGKILL")
            self.assertEqual(stubborn_proc.returncode, -9)

            bad_exit_dir = root / "wd_bad_exit"
            bad_exit_dir.mkdir()
            (bad_exit_dir / "solver.json").write_text(
                json.dumps({"status": "OPTIMAL", "primal_bound": 10.0, "dual_bound": 10.0}),
                encoding="utf-8",
            )
            parsed_bad = bench.parse_rust_solver_output(
                bench.MeasuredProcessResult(
                    returncode=10,
                    stdout="",
                    stderr="verification failed",
                    wall_time_s=0.2,
                    cpu_time_s=0.18,
                    peak_rss_mb=15.0,
                    timed_out=False,
                    signal_name=None,
                ),
                bad_exit_dir / "solver.json",
                bad_exit_dir / "solver.trace.jsonl",
                watchdog_s=30.0,
            )
            self.assertEqual(parsed_bad["status"], "ERROR")
            self.assertIn("exit=10", parsed_bad["error"])

            corrupt_dir = root / "wd_corrupt"
            corrupt_dir.mkdir()
            (corrupt_dir / "solver.json").write_text('{"status": "TIME_', encoding="utf-8")
            (corrupt_dir / "solver.trace.jsonl").write_text(
                json.dumps({"event": "heartbeat", "primal_bound": 42.0, "dual_bound": 30.0, "nodes": 9, "elapsed_s": 0.5})
                + "\n",
                encoding="utf-8",
            )
            parsed_corrupt = bench.parse_rust_solver_output(
                bench.MeasuredProcessResult(
                    returncode=2,
                    stdout="",
                    stderr="",
                    wall_time_s=0.5,
                    cpu_time_s=0.45,
                    peak_rss_mb=15.0,
                    timed_out=False,
                    signal_name=None,
                ),
                corrupt_dir / "solver.json",
                corrupt_dir / "solver.trace.jsonl",
                watchdog_s=30.0,
            )
            self.assertEqual(parsed_corrupt["status"], "ERROR")
            self.assertIn("corrupt solver.json", parsed_corrupt["error"])
            self.assertEqual(parsed_corrupt["primal"], 42.0)
            self.assertEqual(parsed_corrupt["dual"], 30.0)
            self.assertEqual(parsed_corrupt["nodes"], 9)

    def test_cpu_starvation_flag_on_sleeping_vs_cpu_bound_subprocesses(self) -> None:
        self.assertTrue(bench.is_cpu_starved(1.0, 0.69, threads=1))
        self.assertFalse(bench.is_cpu_starved(1.0, 0.70, threads=1))
        self.assertFalse(bench.is_cpu_starved(0.99, 0.01, threads=1))
        self.assertFalse(bench.is_cpu_starved(2.0, 0.50, threads=2))
        self.assertFalse(bench.is_cpu_starved(2.0, None, threads=1))

        sleep_proc = bench.run_subprocess_measured(
            [sys.executable, "-c", "import time; time.sleep(1.05)"],
            timeout_s=10.0,
        )
        self.assertGreaterEqual(sleep_proc.wall_time_s, 1.0)
        self.assertTrue(bench.is_cpu_starved(sleep_proc.wall_time_s, sleep_proc.cpu_time_s, threads=1))

        busy_proc = bench.run_subprocess_measured(
            [
                sys.executable,
                "-c",
                "import time; t=time.perf_counter(); x=0\n"
                "while time.perf_counter()-t < 1.05: x = (x + 1) & 0xffff",
            ],
            timeout_s=10.0,
        )
        self.assertGreaterEqual(busy_proc.wall_time_s, 1.0)
        self.assertFalse(bench.is_cpu_starved(busy_proc.wall_time_s, busy_proc.cpu_time_s, threads=1))

    def test_raw_artifact_persistence_failed_sol_and_full_provenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_artifacts_") as td:
            root = Path(td)
            mps_ok = root / "ok_inst.mps"
            mps_bad = root / "bad_inst.mps"
            mps_text = "NAME t\nROWS\n N  obj\nENDATA\n"
            mps_ok.write_text(mps_text, encoding="utf-8")
            mps_bad.write_text(mps_text, encoding="utf-8")

            fake_bin = root / "fake_edt_solver"
            self._write_exec_script(
                fake_bin,
                """
import json, sys
from pathlib import Path

args = sys.argv[1:]
if args == ["--version"]:
    print("edt-solver 0.1.0")
    sys.exit(0)
if args[:1] == ["solve"] and "--help" in args:
    print("Usage: solve [--trace-jsonl PATH] [--heartbeat-s SEC]")
    sys.exit(0)
if args[:1] == ["check"]:
    if "bad_inst" in args[1]:
        print("FAIL row violation")
        sys.exit(10)
    print("PASS")
    sys.exit(0)
if args[:1] == ["solve"]:
    mps_arg = args[1]
    sol_path = Path(args[args.index("--sol-out") + 1])
    json_path = Path(args[args.index("--json-out") + 1])
    trace_path = Path(args[args.index("--trace-jsonl") + 1])
    assert "--heartbeat-s" in args
    sol_path.write_text("=obj= 10.0\\nx1 1.0\\n", encoding="utf-8")
    json_path.write_text(json.dumps({
        "status": "OPTIMAL",
        "primal_bound": 10.0,
        "dual_bound": 10.0,
        "nodes": 1,
        "lp_iters": 5,
        "work_units": 50,
        "wall_time_s": 0.02,
        "sense": "min",
    }), encoding="utf-8")
    trace_path.write_text(
        json.dumps({"event": "start", "instance": Path(mps_arg).stem, "num_vars": 1, "num_rows": 0, "seed": 42}) + "\\n"
        + json.dumps({"event": "finish", "status": "OPTIMAL", "primal_bound": 10.0, "dual_bound": 10.0, "elapsed_s": 0.02}) + "\\n",
        encoding="utf-8",
    )
    sys.exit(0)
sys.exit(1)
""",
            )
            out_csv = root / "my_run_001.csv"
            with (
                mock.patch.dict(os.environ, {"CLOUD_INSTANCE_TYPE": "c7g.4xlarge"}),
                mock.patch.object(bench, "fetch_tier", return_value=[mps_ok, mps_bad]),
                mock.patch.object(bench, "SOLCHECKER_BIN", root / "no_solchecker"),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.run_benchmark(
                    tier=1,
                    solvers=["edt-solver"],
                    time_limit=5.0,
                    jobs=1,
                    seed=42,
                    check_repeatability=False,
                    out_csv=out_csv,
                    solver_bin=fake_bin,
                    allow_missing_solchecker=True,
                )
            self.assertEqual(rc, 1)
            art_dir = root / "my_run_001_artifacts" / "edt-solver"
            self.assertTrue((art_dir / "ok_inst.json").exists())
            self.assertTrue((art_dir / "ok_inst.trace.jsonl").exists())
            self.assertFalse((art_dir / "ok_inst.sol").exists())
            self.assertTrue((art_dir / "bad_inst.json").exists())
            self.assertTrue((art_dir / "bad_inst.trace.jsonl").exists())
            self.assertTrue((art_dir / "bad_inst.sol").exists())

            meta = json.loads(bench.meta_path_for_csv(out_csv).read_text(encoding="utf-8"))
            self.assertEqual(meta["run_id"], "my_run_001")
            self.assertEqual(meta["raw_artifacts_dir"], str(root / "my_run_001_artifacts"))
            self.assertEqual(len(meta["git_commit"]), 40)
            self.assertEqual(meta["binary_sha256"], bench.file_sha256(fake_bin))
            self.assertEqual(meta["threads"], 1)
            self.assertEqual(meta["jobs"], 1)
            self.assertEqual(meta["cloud_instance_type"], "c7g.4xlarge")
            self.assertEqual(meta["cpu_starved_runs"], 0)
            for field_name in (
                "cpu_model",
                "cpu_count_logical",
                "os_platform",
                "kernel",
                "hostname",
            ):
                self.assertTrue(meta.get(field_name), f"missing provenance field {field_name}")

            ledger_lines = (root / "results" / "experiments.jsonl").read_text(encoding="utf-8").strip().splitlines()
            rec = json.loads(ledger_lines[-1])
            self.assertEqual(rec["run_id"], "my_run_001")
            self.assertEqual(rec["cloud_instance_type"], "c7g.4xlarge")
            self.assertEqual(rec["cpu_starved_runs"], 0)

    def test_split_deterministic_gate_slowdown_attribution_speedup_and_aa_null(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_split_det_") as td:
            root = Path(td)
            models = [f"m{i:02d}" for i in range(12)]
            base: dict[str, bench.RunResult] = {}
            cand_slow: dict[str, bench.RunResult] = {}
            cand_fast: dict[str, bench.RunResult] = {}

            for i, m in enumerate(models):
                b_json = root / f"{m}_base.json"
                s_json = root / f"{m}_slow.json"
                f_json = root / f"{m}_fast.json"
                b_time = 1.0 + 0.1 * i
                b_json.write_text(
                    json.dumps(
                        {
                            "telemetry": {
                                "profiler": {
                                    "lp_solve": {"time_s": 0.4 * b_time},
                                    "propagation": {"time_s": 0.5 * b_time},
                                    "cuts": {"time_s": 0.1 * b_time},
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                s_json.write_text(
                    json.dumps(
                        {
                            "telemetry": {
                                "profiler": {
                                    "lp_solve": {"time_s": 0.4 * b_time},
                                    "propagation": {"time_s": 1.5 * b_time},
                                    "cuts": {"time_s": 0.1 * b_time},
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                f_json.write_text(
                    json.dumps(
                        {
                            "telemetry": {
                                "profiler": {
                                    "lp_solve": {"time_s": 0.25 * b_time},
                                    "propagation": {"time_s": 0.45 * b_time},
                                    "cuts": {"time_s": 0.1 * b_time},
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                base[m] = self._mk_res(m, wall_time_s=b_time, cpu_time_s=b_time, raw_json_path=str(b_json))
                cand_slow[m] = self._mk_res(
                    m, wall_time_s=2.0 * b_time, cpu_time_s=2.0 * b_time, raw_json_path=str(s_json)
                )
                cand_fast[m] = self._mk_res(
                    m, wall_time_s=0.8 * b_time, cpu_time_s=0.8 * b_time, raw_json_path=str(f_json)
                )

            rep_slow = gate.evaluate_stage2_batch(
                base,
                cand_slow,
                models,
                is_final_batch=True,
                allow_accept=True,
                primary_metric="pdi",
                collapse_untouched=True,
                n_boot=400,
            )
            self.assertEqual(rep_slow["n_untouched"], len(models))
            self.assertEqual(rep_slow["n_changed"], 0)
            self.assertEqual(rep_slow["verdict"], "EARLY_REJECT")
            self.assertAlmostEqual(rep_slow["untouched_cpu_ratio"], 2.0, places=4)
            self.assertTrue(any("propagation" in r for r in rep_slow["reasons"]))
            self.assertTrue(any("propagation" in c for c in rep_slow["top_regressed_components"]))

            rep_fast = gate.evaluate_stage2_batch(
                base,
                cand_fast,
                models,
                is_final_batch=True,
                allow_accept=True,
                primary_metric="cpu_time",
                collapse_untouched=True,
                n_boot=400,
            )
            self.assertEqual(rep_fast["verdict"], "ACCEPT")
            self.assertAlmostEqual(rep_fast["untouched_cpu_ratio"], 0.8, places=4)
            self.assertTrue(any("lp_solve" in c for c in rep_fast["top_improved_components"]))

            med = gate._median_repeat_result(
                [
                    self._mk_res("r", wall_time_s=1.5, cpu_time_s=1.4),
                    self._mk_res("r", wall_time_s=1.0, cpu_time_s=0.9),
                    self._mk_res("r", wall_time_s=1.2, cpu_time_s=1.1),
                ]
            )
            self.assertAlmostEqual(med.cpu_time_s, 1.1, places=9)

            rng = random.Random(20261217)
            aa_models = [f"aa_{i:02d}" for i in range(24)]
            false_accepts = 0
            n_trials = 200
            for trial in range(n_trials):
                aa_base: dict[str, bench.RunResult] = {}
                aa_cand: dict[str, bench.RunResult] = {}
                for i, m in enumerate(aa_models):
                    t0 = 0.5 + 0.1 * i
                    tb = t0 * math.exp(rng.gauss(0.0, 0.04))
                    tc = t0 * math.exp(rng.gauss(0.0, 0.04))
                    aa_base[m] = self._mk_res(m, wall_time_s=tb, cpu_time_s=tb)
                    aa_cand[m] = self._mk_res(m, wall_time_s=tc, cpu_time_s=tc)
                rep = gate.replay_sequential_batches(
                    aa_base,
                    aa_cand,
                    aa_models,
                    batch_sizes=(12, 24),
                    n_boot=300,
                    boot_seed=7000 + trial,
                    primary_metric="cpu_time",
                    collapse_untouched=True,
                )
                if rep["verdict"] == "ACCEPT":
                    false_accepts += 1
            self.assertLess(
                false_accepts / n_trials,
                0.05,
                f"cpu_time A/A false-accept rate too high: {false_accepts}/{n_trials}",
            )

    def test_maximisation_sense_consistency_and_gate_bounds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_max_sense_") as td:
            root = Path(td)
            mps_max_2line = root / "max_two.mps"
            mps_max_2line.write_text("NAME m1\nOBJSENSE\n MAX\nROWS\n N  obj\nENDATA\n", encoding="utf-8")
            mps_max_gz = root / "max_inline.mps.gz"
            with gzip.open(mps_max_gz, "wt", encoding="utf-8") as fh:
                fh.write("NAME m2\nOBJSENSE MAXIMIZE\nROWS\n N  obj\nENDATA\n")
            mps_min = root / "min_def.mps"
            mps_min.write_text("NAME m3\nROWS\n N  obj\nENDATA\n", encoding="utf-8")

            self.assertEqual(bench.parse_mps_obj_sense(mps_max_2line), "max")
            self.assertEqual(bench.parse_mps_obj_sense(mps_max_gz), "max")
            self.assertEqual(bench.parse_mps_obj_sense(mps_min), "min")

            self.assertEqual(
                bench.validate_self_consistency("TIME_LIMIT", 80.0, 100.0, True, sense="max"), []
            )
            ok_max, errs_max = bench.check_solu_consistency(
                "TIME_LIMIT", 80.0, 100.0, bench.SoluEntry("opt", 90.0), has_sol=True, sense="max"
            )
            self.assertTrue(ok_max, errs_max)

            inv_errs = bench.validate_self_consistency("TIME_LIMIT", 105.0, 100.0, True, sense="max")
            self.assertTrue(any("inverted bounds" in e for e in inv_errs))

            ok_bad_d, errs_bad_d = bench.check_solu_consistency(
                "TIME_LIMIT", 80.0, 85.0, bench.SoluEntry("opt", 90.0), has_sol=True, sense="max"
            )
            self.assertFalse(ok_bad_d)
            self.assertTrue(any("invalid dual bound" in e for e in errs_bad_d))

            ok_bad_p, errs_bad_p = bench.check_solu_consistency(
                "TIME_LIMIT", 95.0, 100.0, bench.SoluEntry("opt", 90.0), has_sol=True, sense="max"
            )
            self.assertFalse(ok_bad_p)
            self.assertTrue(any("impossible primal" in e for e in errs_bad_p))

            r_opt = self._mk_res("max_p", solver="highs", status="OPTIMAL", primal=90.0, dual=90.0, sense="max")
            r_tl_ok = self._mk_res("max_p", solver="edt-solver", status="TIME_LIMIT", primal=80.0, dual=100.0, sense="max")
            bench.check_cross_solver_consistency([r_opt, r_tl_ok])
            self.assertTrue(r_tl_ok.solu_ok)
            self.assertEqual(r_tl_ok.errors, [])

            r_tl_bad = self._mk_res("max_p", solver="edt-solver", status="TIME_LIMIT", primal=80.0, dual=85.0, sense="max")
            bench.check_cross_solver_consistency([r_opt, r_tl_bad])
            self.assertFalse(r_tl_bad.solu_ok)
            self.assertTrue(any("cross-solver contradiction" in e for e in r_tl_bad.errors))

            b_max = self._mk_res("mx", status="TIME_LIMIT", primal=80.0, dual=110.0, gap_pct=27.27, sense="max")
            c_max = self._mk_res("mx", status="TIME_LIMIT", primal=85.0, dual=100.0, gap_pct=15.0, sense="max")
            ub = gate._summarize_unsolved_bounds([(b_max, c_max, "changed")])
            self.assertEqual(ub["primal_better"], 1)
            self.assertEqual(ub["primal_worse"], 0)
            self.assertEqual(ub["dual_better"], 1)
            self.assertEqual(ub["dual_worse"], 0)

            order_path = root / "order.json"
            order_path.write_text(json.dumps({"order_240": ["mx"]}), encoding="utf-8")
            base_root_csv = root / "root_base.csv"
            gate._write_dict_csv_atomic(
                base_root_csv,
                gate.STAGE0_ROOT_FIELDS,
                [
                    {
                        "instance": "mx",
                        "status": "NODE_LIMIT",
                        "sense": "max",
                        "primal": 80.0,
                        "dual": 110.0,
                        "root_bound_before_cuts": 120.0,
                        "root_bound_after_cuts": 110.0,
                        "cuts_s": 0.1,
                        "cuts_applied": 2,
                        "lp_iters": 50,
                        "presolve_s": 0.01,
                        "root_lp_s": 0.02,
                        "wall_time_s": 0.2,
                        "check_ok": True,
                        "solchecker_ok": True,
                        "solu_ok": True,
                        "failed": False,
                        "errors": "",
                    }
                ],
            )
            fake_bin = root / "fake_root_bin"
            fake_bin.write_bytes(b"bin")
            cand_root_res = self._mk_res(
                "mx",
                status="NODE_LIMIT",
                primal=80.0,
                dual=100.0,
                root_lp_bound=120.0,
                root_bound_after_cuts=100.0,
                wall_time_s=0.2,
                sense="max",
            )
            out_buf = io.StringIO()
            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"mx": mps_max_2line}),
                mock.patch.object(gate, "run_solver_eval", return_value=cand_root_res),
                mock.patch.object(bench, "parse_solu", return_value={"mx": bench.SoluEntry("opt", 90.0)}),
                redirect_stdout(out_buf),
            ):
                rc_root = gate.main(
                    [
                        "stage0",
                        "--mode",
                        "root",
                        "--n",
                        "1",
                        "--jobs",
                        "1",
                        "--solver-bin",
                        str(fake_bin),
                        "--baseline-csv",
                        str(base_root_csv),
                        "--out",
                        str(root / "root_cand.csv"),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc_root, 0)
            self.assertIn("tightened=1 loosened=0", out_buf.getvalue())
            self.assertIn("mean_gap_closed_delta=+33.33pp", out_buf.getvalue())

    def test_run_anchor_fails_upfront_on_missing_baseline_orders(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_anchor_upfront_") as td:
            root = Path(td)
            solver_bin = root / "solver_bin"
            solver_bin.write_bytes(b"bin")
            order_path = root / "order.json"
            order_path.write_text(
                json.dumps({"order_240": ["m0"], "anchor_60": ["m0"]}),
                encoding="utf-8",
            )
            base_csv = root / "anchor_base_only_order0.csv"
            gate.write_anchor_csv_atomic(base_csv, [(42, self._mk_res("m0"))])
            out_csv = root / "anchor_out.csv"

            eval_mock = mock.Mock()
            err_buf = io.StringIO()
            with (
                mock.patch.object(gate, "run_solver_eval", eval_mock),
                mock.patch.object(gate, "resolve_mps_paths") as resolve_mock,
                redirect_stderr(err_buf),
                redirect_stdout(io.StringIO()),
            ):
                rc = gate.main(
                    [
                        "anchor",
                        "--n",
                        "1",
                        "--seeds",
                        "42",
                        "--orders",
                        "0,17",
                        "--jobs",
                        "1",
                        "--solver-bin",
                        str(solver_bin),
                        "--baseline-csv",
                        str(base_csv),
                        "--out",
                        str(out_csv),
                        "--order-json",
                        str(order_path),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("missing requested orders [17]", err_buf.getvalue())
            self.assertEqual(eval_mock.call_count, 0)
            self.assertEqual(resolve_mock.call_count, 0)

    def test_untouched_speed_audit_underpowered_below_min_models(self) -> None:
        changed_names = [f"ch_{i:02d}" for i in range(47)]
        all_48 = changed_names + ["u_00"]
        base_48: dict[str, bench.RunResult] = {}
        cand_48_neutral: dict[str, bench.RunResult] = {}
        cand_48_win: dict[str, bench.RunResult] = {}
        for i, m in enumerate(changed_names):
            base_48[m] = self._mk_res(m, nodes=100 + i, lp_iters=1000, wall_time_s=1.0, cpu_time_s=1.0, pdi=0.50)
            cand_48_neutral[m] = self._mk_res(m, nodes=90 + i, lp_iters=950, wall_time_s=1.0, cpu_time_s=1.0, pdi=0.50)
            cand_48_win[m] = self._mk_res(m, nodes=80 + i, lp_iters=900, wall_time_s=0.9, cpu_time_s=0.9, pdi=0.30)
        base_48["u_00"] = self._mk_res("u_00", nodes=50, lp_iters=500, wall_time_s=1.0, cpu_time_s=1.0, pdi=0.20)
        cand_48_neutral["u_00"] = self._mk_res("u_00", nodes=50, lp_iters=500, wall_time_s=1.08, cpu_time_s=1.08, pdi=0.20)
        cand_48_win["u_00"] = self._mk_res("u_00", nodes=50, lp_iters=500, wall_time_s=1.08, cpu_time_s=1.08, pdi=0.20)

        rep_neutral = gate.evaluate_stage2_batch(
            base_48,
            cand_48_neutral,
            all_48,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
            collapse_untouched=True,
            n_boot=300,
        )
        self.assertEqual(rep_neutral["n_changed"], 47)
        self.assertEqual(rep_neutral["n_untouched"], 1)
        self.assertEqual(rep_neutral["ci_untouched_cpu_ratio"]["n"], 1)
        self.assertAlmostEqual(rep_neutral["untouched_cpu_ratio"], 1.08, places=6)
        self.assertEqual(rep_neutral["verdict"], "REJECT_NEUTRAL")
        self.assertFalse(any("untouched_cpu_ratio" in r for r in rep_neutral["reasons"]))

        rep_neutral["batch_index"] = 1
        rep_neutral["batch_size"] = 48
        buf = io.StringIO()
        with redirect_stdout(buf):
            gate.print_stage2_batch_table([rep_neutral])
        out = buf.getvalue()
        self.assertIn("Untouched speed audit (n=1): 1.080x", out)
        self.assertIn("underpowered n<5, not gated", out)

        rep_win = gate.evaluate_stage2_batch(
            base_48,
            cand_48_win,
            all_48,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
            collapse_untouched=True,
            n_boot=300,
        )
        self.assertEqual(rep_win["verdict"], "ACCEPT")

        base_one = {"u_00": self._mk_res("u_00", wall_time_s=1.0, cpu_time_s=1.0)}
        cand_one_fast = {"u_00": self._mk_res("u_00", wall_time_s=0.95, cpu_time_s=0.95)}
        rep_one_fast = gate.evaluate_stage2_batch(
            base_one,
            cand_one_fast,
            ["u_00"],
            is_final_batch=True,
            allow_accept=True,
            primary_metric="cpu_time",
            collapse_untouched=True,
            n_boot=300,
        )
        self.assertEqual(rep_one_fast["ci_untouched_cpu_ratio"]["n"], 1)
        self.assertAlmostEqual(rep_one_fast["untouched_cpu_ratio"], 0.95, places=6)
        self.assertEqual(rep_one_fast["verdict"], "REJECT_NEUTRAL")

        four_names = [f"m_{i}" for i in range(4)]
        base_four = {m: self._mk_res(m, nodes=50, wall_time_s=1.0, cpu_time_s=1.0) for m in four_names}
        cand_four = {
            m: self._mk_res(m, nodes=(40 if i < 2 else 50), wall_time_s=0.90, cpu_time_s=0.90)
            for i, m in enumerate(four_names)
        }
        rep_four = gate.evaluate_stage2_batch(
            base_four,
            cand_four,
            four_names,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="cpu_time",
            collapse_untouched=True,
            n_boot=300,
        )
        self.assertEqual(rep_four["ci_cpu_ratio"]["n"], 4)
        self.assertEqual(rep_four["verdict"], "REJECT_NEUTRAL")

        five_names = [f"u_{i}" for i in range(5)]
        base_five = {m: self._mk_res(m, wall_time_s=1.0, cpu_time_s=1.0) for m in five_names}
        cand_five_slow = {m: self._mk_res(m, wall_time_s=1.08, cpu_time_s=1.08) for m in five_names}
        cand_five_fast = {m: self._mk_res(m, wall_time_s=0.95, cpu_time_s=0.95) for m in five_names}
        rep_five_slow = gate.evaluate_stage2_batch(
            base_five,
            cand_five_slow,
            five_names,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="pdi",
            collapse_untouched=True,
            n_boot=300,
        )
        self.assertEqual(rep_five_slow["verdict"], "EARLY_REJECT")
        rep_five_fast = gate.evaluate_stage2_batch(
            base_five,
            cand_five_fast,
            five_names,
            is_final_batch=True,
            allow_accept=True,
            primary_metric="cpu_time",
            collapse_untouched=True,
            n_boot=300,
        )
        self.assertEqual(rep_five_fast["verdict"], "ACCEPT")

    def test_non_permuted_repeats_preserve_distinct_raw_artifacts_and_median_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_nonperm_repeats_") as td:
            root = Path(td)
            mps = root / "inst_r.mps"
            mps.write_text("NAME inst_r\nROWS\n N  obj\nENDATA\n", encoding="utf-8")
            order_path = root / "order.json"
            order_path.write_text(json.dumps({"order_240": ["inst_r"]}), encoding="utf-8")

            def _make_counting_solver(path: Path, counter_file: Path, tag: str) -> None:
                self._write_exec_script(
                    path,
                    f"""
import json, sys, time
from pathlib import Path

args = sys.argv[1:]
if args == ["--version"]:
    print("edt-solver 0.1.0")
    sys.exit(0)
if args[:1] == ["solve"] and "--help" in args:
    print("Usage: solve [--trace-jsonl PATH] [--heartbeat-s SEC]")
    sys.exit(0)
if args[:1] == ["check"]:
    print("PASS")
    sys.exit(0)
if args[:1] == ["solve"]:
    cpath = Path({str(counter_file)!r})
    idx = int(cpath.read_text(encoding="utf-8")) if cpath.exists() else 0
    cpath.write_text(str(idx + 1), encoding="utf-8")
    if idx == 0:
        t0 = time.perf_counter()
        x = 0
        while time.perf_counter() - t0 < 0.08:
            x = (x + 1) & 0xffff
    sol_path = Path(args[args.index("--sol-out") + 1])
    json_path = Path(args[args.index("--json-out") + 1])
    trace_path = Path(args[args.index("--trace-jsonl") + 1])
    sol_path.write_text("=obj= 10.0\\nx1 1.0\\n", encoding="utf-8")
    json_path.write_text(json.dumps({{
        "status": "OPTIMAL",
        "primal_bound": 10.0,
        "dual_bound": 10.0,
        "nodes": 1,
        "lp_iters": 5,
        "wall_time_s": 0.08 if idx == 0 else 0.01,
        "sense": "min",
        "repeat_marker": f"{tag}_call_{{idx}}",
    }}), encoding="utf-8")
    trace_path.write_text(
        json.dumps({{"event": "start", "marker": f"{tag}_call_{{idx}}"}}) + "\\n"
        + json.dumps({{"event": "finish", "status": "OPTIMAL", "primal_bound": 10.0, "dual_bound": 10.0, "elapsed_s": 0.02}}) + "\\n",
        encoding="utf-8",
    )
    sys.exit(0)
sys.exit(1)
""",
                )

            cand_bin = root / "cand_solver"
            base_bin = root / "base_solver"
            _make_counting_solver(cand_bin, root / "cand_cnt.txt", "cand")
            _make_counting_solver(base_bin, root / "base_cnt.txt", "base")

            base_csv = root / "base.csv"
            bench.write_results_csv_atomic(base_csv, [self._mk_res("inst_r", wall_time_s=0.05, cpu_time_s=0.05)])
            out_standalone = root / "cand_standalone.csv"
            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"inst_r": mps}),
                mock.patch.object(bench, "SOLCHECKER_BIN", root / "no_solchecker"),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                gate.main([
                    "stage2",
                    "--batches", "1",
                    "--jobs", "1",
                    "--repeats", "2",
                    "--baseline-csv", str(base_csv),
                    "--solver-bin", str(cand_bin),
                    "--out", str(out_standalone),
                    "--order-json", str(order_path),
                ])

            art_standalone = root / "cand_standalone_artifacts" / "edt-solver"
            self.assertTrue((art_standalone / "inst_r.rep0.json").exists())
            self.assertTrue((art_standalone / "inst_r.rep1.json").exists())
            self.assertTrue((art_standalone / "inst_r.rep0.trace.jsonl").exists())
            self.assertTrue((art_standalone / "inst_r.rep1.trace.jsonl").exists())
            self.assertFalse((art_standalone / "inst_r.json").exists())
            rep0_data = json.loads((art_standalone / "inst_r.rep0.json").read_text(encoding="utf-8"))
            rep1_data = json.loads((art_standalone / "inst_r.rep1.json").read_text(encoding="utf-8"))
            self.assertEqual(rep0_data["repeat_marker"], "cand_call_0")
            self.assertEqual(rep1_data["repeat_marker"], "cand_call_1")
            loaded_standalone = gate.load_solver_results_csv(out_standalone)["inst_r"]
            self.assertIsNotNone(loaded_standalone.raw_json_path)
            self.assertTrue(loaded_standalone.raw_json_path.endswith("inst_r.rep0.json"))
            chosen_data = json.loads(Path(loaded_standalone.raw_json_path).read_text(encoding="utf-8"))
            self.assertEqual(chosen_data["repeat_marker"], "cand_call_0")

            (root / "cand_cnt.txt").unlink(missing_ok=True)
            (root / "base_cnt.txt").unlink(missing_ok=True)
            out_inter_cand = root / "inter_cand.csv"
            out_inter_base = root / "inter_base.csv"
            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"inst_r": mps}),
                mock.patch.object(bench, "SOLCHECKER_BIN", root / "no_solchecker"),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                gate.main([
                    "stage2",
                    "--batches", "1",
                    "--jobs", "1",
                    "--repeats", "2",
                    "--baseline-bin", str(base_bin),
                    "--baseline-out", str(out_inter_base),
                    "--solver-bin", str(cand_bin),
                    "--out", str(out_inter_cand),
                    "--order-json", str(order_path),
                ])

            for art_root in (root / "inter_cand_artifacts", root / "inter_base_artifacts"):
                sdir = art_root / "edt-solver"
                self.assertTrue((sdir / "inst_r.rep0.json").exists())
                self.assertTrue((sdir / "inst_r.rep1.json").exists())
                self.assertTrue((sdir / "inst_r.rep0.trace.jsonl").exists())
                self.assertTrue((sdir / "inst_r.rep1.trace.jsonl").exists())
                self.assertFalse((sdir / "inst_r.json").exists())
            loaded_ic = gate.load_solver_results_csv(out_inter_cand)["inst_r"]
            loaded_ib = gate.load_solver_results_csv(out_inter_base)["inst_r"]
            self.assertTrue((loaded_ic.raw_json_path or "").endswith("inst_r.rep0.json"))
            self.assertTrue((loaded_ib.raw_json_path or "").endswith("inst_r.rep0.json"))

    def test_stage0_presolve_counts_actual_cpu_starved_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate_stage0_pre_starved_") as td:
            root = Path(td)
            mps_a = root / "a.mps"
            mps_b = root / "b.mps"
            mps_a.write_text("NAME a\nROWS\n N  obj\nENDATA\n", encoding="utf-8")
            mps_b.write_text("NAME b\nROWS\n N  obj\nENDATA\n", encoding="utf-8")
            order_path = root / "order.json"
            order_path.write_text(json.dumps({"order_240": ["a", "b"]}), encoding="utf-8")
            fake_bin = root / "fake_bin"
            fake_bin.write_bytes(b"bin")
            out_csv = root / "stage0_pre.csv"

            def fake_measured(cmd, *, cwd=None, timeout_s=10.0, **_kwargs):
                json_out = Path(cmd[cmd.index("--json-out") + 1])
                mps_arg = Path(cmd[2]).stem
                json_out.write_text(
                    json.dumps({"status": "TIME_LIMIT", "phases": {"presolve_s": 0.1}}),
                    encoding="utf-8",
                )
                is_starved_inst = mps_arg == "a"
                return bench.MeasuredProcessResult(
                    returncode=0,
                    stdout="",
                    stderr="",
                    wall_time_s=2.0,
                    cpu_time_s=0.5 if is_starved_inst else 1.9,
                    peak_rss_mb=12.0,
                    timed_out=False,
                    signal_name=None,
                )

            with (
                mock.patch.object(gate, "resolve_mps_paths", return_value={"a": mps_a, "b": mps_b}),
                mock.patch.object(bench, "run_subprocess_measured", side_effect=fake_measured),
                mock.patch.object(bench, "parse_solu", return_value={}),
                mock.patch.object(bench, "BENCH_DIR", root),
                redirect_stdout(io.StringIO()),
            ):
                rc = gate.main([
                    "stage0",
                    "--mode", "presolve",
                    "--n", "2",
                    "--jobs", "1",
                    "--solver-bin", str(fake_bin),
                    "--out", str(out_csv),
                    "--order-json", str(order_path),
                ])
            self.assertEqual(rc, 0)
            meta = json.loads(bench.meta_path_for_csv(out_csv).read_text(encoding="utf-8"))
            self.assertEqual(meta["cpu_starved_runs"], 1)


if __name__ == "__main__":
    unittest.main()
