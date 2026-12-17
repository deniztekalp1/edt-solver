#!/usr/bin/env python3

from __future__ import annotations

import itertools as it
import json
import sys
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_counterfactual as rc  # noqa: E402


def make_header(fp: str = "0123456789abcdef", seed: int = 42, version: int = 1) -> dict:
    return {
        "kind": "header",
        "schema_version": version,
        "instance": "unit",
        "model_fingerprint": fp,
        "seed": seed,
        "threads": 1,
        "deterministic": True,
        "node_limit": None,
        "lp_iter_limit": None,
        "work_limit": None,
        "max_bytes": 65536,
        "disabled_components": [],
    }


def make_epoch(
    seq: int,
    epoch: int = 0,
    reason: str = "initial_tree",
    mfp: str = "aaaaaaaaaaaaaaaa",
    cut_scope: str = "global",
    base_lb: list | None = None,
    base_ub: list | None = None,
) -> dict:
    lb = [0.0, 0.0] if base_lb is None else base_lb
    ub = [1.0, 1.0] if base_ub is None else base_ub
    return {
        "kind": "epoch",
        "seq": seq,
        "epoch": epoch,
        "reason": reason,
        "matrix_fingerprint": mfp,
        "num_cols": len(lb),
        "num_rows": 1,
        "num_base_rows": 1,
        "num_cut_rows": 0,
        "cut_scope": cut_scope,
        "incumbent_min_obj": None,
        "incumbent_dependent_bounds": False,
        "base_lb": lb,
        "base_ub": ub,
        "int_vars": list(range(len(lb))),
    }


def make_cert(
    cut_scope: str = "global",
    incumbent_dependent: bool = False,
    multiplier: float = 1.0,
    side: float = 0.0,
    is_upper_side: bool = True,
    cols: list[int] | None = None,
    vals: list[float] | None = None,
) -> dict:
    return {
        "cut_scope": cut_scope,
        "incumbent_dependent": incumbent_dependent,
        "rows": [
            {
                "row_idx": 0,
                "multiplier": multiplier,
                "side": side,
                "is_upper_side": is_upper_side,
                "cols": [0, 1] if cols is None else cols,
                "vals": [1.0, 1.0] if vals is None else vals,
            }
        ],
    }


def make_node(
    seq: int,
    node_id: int,
    *,
    epoch: int = 0,
    mfp: str = "aaaaaaaaaaaaaaaa",
    cut_scope: str = "global",
    deltas: list | None = None,
    lp_status: str = "infeasible",
    lp_iters: int = 3,
    node_work: int = 10,
    cert: dict | None = None,
) -> dict:
    return {
        "kind": "node_lp",
        "seq": seq,
        "epoch": epoch,
        "worker": 0,
        "node_id": node_id,
        "parent_id": 0,
        "depth": 1,
        "matrix_fingerprint": mfp,
        "cut_scope": cut_scope,
        "incumbent_min_obj": None,
        "dual_cutoff_active": False,
        "has_rc_fix_delta": False,
        "bound_deltas": [] if deltas is None else deltas,
        "lp_status": lp_status,
        "lp_iters": lp_iters,
        "lp_obj": None,
        "work_units": node_id * 10,
        "node_work": node_work,
        "certificate": cert,
    }


def make_summary(seq: int, dropped: int = 0) -> dict:
    return {
        "kind": "summary",
        "seq": seq,
        "schema_version": 1,
        "max_bytes": 65536,
        "bytes_used": 512,
        "emitted_events": seq,
        "dropped_events": dropped,
        "dropped_bytes": dropped * 100,
        "truncated": dropped > 0,
        "first_dropped_seq": 2 if dropped > 0 else None,
    }


class TestCounterfactualReplay(unittest.TestCase):
    def test_exact_rational_oracle_on_signed_boxes(self) -> None:
        checked = 0
        for coeffs in it.product((-2, -1, 1, 2), repeat=3):
            for rhs in range(-3, 4):
                row = ({j: Q(c) for j, c in enumerate(coeffs)}, Q(rhs))
                for box in it.product(((-1, 0), (0, 0), (0, 1)), repeat=3):
                    feasible = [
                        x
                        for x in it.product(*(range(lo, hi + 1) for lo, hi in box))
                        if sum(c * xj for c, xj in zip(coeffs, x, strict=True)) <= rhs
                    ]
                    decision = rc.inspect_box(row, list(box), {0, 1, 2})
                    if decision == "prune":
                        self.assertEqual(feasible, [])
                    elif decision == "tighten":
                        self.assertTrue(
                            any(
                                any(all(x[j] != end for x in feasible) for end in bounds)
                                for j, bounds in enumerate(box)
                                if bounds[0] != bounds[1]
                            )
                        )
                    checked += 1
        self.assertGreater(checked, 10_000)

    def test_resets_at_restart_model_change_and_seq_gap(self) -> None:
        cert = make_cert(side=0.0, cols=[0, 1], vals=[1.0, 1.0])
        records = [
            make_header(),
            make_epoch(1, epoch=0, reason="initial_tree", mfp="aaaa"),
            make_node(2, 1, epoch=0, mfp="aaaa", deltas=[[0, 1.0, 1.0]], cert=cert),
            make_node(3, 2, epoch=0, mfp="aaaa", deltas=[[0, 1.0, 1.0]], lp_iters=7, node_work=33),
            make_epoch(4, epoch=1, reason="search_restart", mfp="aaaa"),
            make_node(5, 3, epoch=1, mfp="aaaa", deltas=[[0, 1.0, 1.0]], cert=cert),
            make_epoch(6, epoch=2, reason="model_changed", mfp="bbbb"),
            make_node(7, 4, epoch=2, mfp="bbbb", deltas=[[0, 1.0, 1.0]], cert=cert),
            make_node(9, 5, epoch=2, mfp="bbbb", deltas=[[0, 1.0, 1.0]]),
            make_summary(10, dropped=1),
        ]
        rep = rc.replay_records(records, keep=4)
        self.assertEqual(rep.nodes, 5)
        self.assertEqual(rep.rays, 3)
        self.assertEqual(rep.separating, 3)
        self.assertEqual(rep.later_checked, 1)
        self.assertEqual(rep.prunable, 1)
        self.assertEqual(rep.lp_iters_at_prunable, 7)
        self.assertEqual(rep.work_at_prunable, 33)
        self.assertEqual(rep.resets_restart, 1)
        self.assertEqual(rep.resets_model_change, 1)
        self.assertEqual(rep.resets_gap, 1)
        self.assertEqual(rep.dropped_events, 1)
        self.assertTrue(rep.truncated)

    def test_rejects_invalid_scope_and_mismatched_inputs(self) -> None:
        base_ok = [make_header(), make_epoch(1), make_summary(2)]
        cases = [
            ("unsupported_schema_version", [make_header(version=99), make_summary(1)], {}),
            ("mismatched_model_fingerprint", base_ok, {"expect_model_fingerprint": "deadbeefdeadbeef"}),
            ("mismatched_seed", base_ok, {"expect_seed": 999}),
            (
                "local_only_certificate_scope",
                [
                    make_header(),
                    make_epoch(1),
                    make_node(2, 1, deltas=[[0, 1.0, 1.0]], cert=make_cert(cut_scope="local_only")),
                    make_summary(3),
                ],
                {},
            ),
            (
                "mismatched_node_matrix_fingerprint",
                [make_header(), make_epoch(1, mfp="aaaa"), make_node(2, 1, mfp="bbbb"), make_summary(3)],
                {},
            ),
            (
                "out_of_range_certificate_column",
                [
                    make_header(),
                    make_epoch(1),
                    make_node(2, 1, deltas=[[0, 1.0, 1.0]], cert=make_cert(cols=[0, 99], vals=[1.0, 1.0])),
                    make_summary(3),
                ],
                {},
            ),
            (
                "multiplier_sign_disagrees_with_is_upper_side",
                [
                    make_header(),
                    make_epoch(1),
                    make_node(
                        2,
                        1,
                        deltas=[[0, 1.0, 1.0]],
                        cert=make_cert(multiplier=-1.0, is_upper_side=True),
                    ),
                    make_summary(3),
                ],
                {},
            ),
            (
                "retained_proof_pruning_optimal_lp",
                [
                    make_header(),
                    make_epoch(1),
                    make_node(2, 1, deltas=[[0, 1.0, 1.0]], cert=make_cert(side=0.0)),
                    make_node(3, 2, deltas=[[0, 1.0, 1.0]], lp_status="optimal"),
                    make_summary(4),
                ],
                {},
            ),
        ]
        for case, recs, kwargs in cases:
            with self.subTest(case=case):
                with self.assertRaises(rc.ReplayValidationError):
                    rc.replay_records(recs, **kwargs)

    def test_skips_incumbent_dependent_certificate_by_default_and_replays_deterministically(self) -> None:
        cert = make_cert(incumbent_dependent=True, side=0.0)
        records = [
            make_header(),
            make_epoch(1),
            make_node(2, 1, deltas=[[0, 1.0, 1.0]], cert=cert),
            make_node(3, 2, deltas=[[0, 1.0, 1.0]]),
            make_summary(4),
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trace.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            r1 = rc.replay_file(p, keep=4)
            r2 = rc.replay_file(p, keep=4)
            self.assertEqual(r1, r2)
            self.assertEqual(r1.skipped_incumbent_dependent, 1)
            self.assertEqual(r1.separating, 0)
            r_allow = rc.replay_file(p, keep=4, allow_incumbent_dependent=True)
            self.assertEqual(r_allow.separating, 1)
            self.assertEqual(r_allow.prunable, 1)


if __name__ == "__main__":
    unittest.main()
