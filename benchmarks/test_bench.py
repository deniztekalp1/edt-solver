#!/usr/bin/env python3
"""Adversarial unit tests for benchmarks/bench.py verification logic.

Ensures the benchmark harness rejects bogus, incomplete, or contradictory solver outputs
and never silently approves invalid answers.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402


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
            solver="solver",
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


if __name__ == "__main__":
    unittest.main()
