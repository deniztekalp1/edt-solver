#!/usr/bin/env python3
"""Independent exact rational counterfactual replay for archived schema-v1 replay traces.

Reads archived JSONL traces (live `--replay-trace` capture was retired in PR #178) without
feeding anything back into solver decisions. Validates schema version, fingerprints, scopes,
bounds, and sequence continuity, resetting retained proofs at restarts, model changes,
and trace gaps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction as Q
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSION = 1
SLACK_MARGIN = Q(1, 100_000)


class ReplayValidationError(ValueError):
    """Raised when a trace violates schema, scope, fingerprint, or bound contracts."""


@dataclass(frozen=True)
class ActiveEpoch:
    epoch_id: int
    matrix_fp: str
    base_box: list[tuple[float, float]]
    int_vars: set[int]

    @property
    def num_cols(self) -> int:
        return len(self.base_box)


@dataclass(frozen=True)
class ReplayReport:
    instance: str
    model_fingerprint: str
    schema_version: int
    seed: int
    threads: int
    nodes: int
    rays: int
    separating: int
    later_checked: int
    prunable: int
    tighter: int
    lp_iters_at_prunable: int
    work_at_prunable: int
    full_scan_terms: int
    resets_restart: int
    resets_model_change: int
    resets_gap: int
    skipped_incumbent_dependent: int
    dropped_events: int
    truncated: bool
    trace_bytes: int


def parse_bound(raw: Any, label: str) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isnan(val):
            raise ReplayValidationError(f"{label}: NaN bound is invalid")
        return val
    if raw in ("+inf", "inf", "Infinity"):
        return math.inf
    if raw in ("-inf", "-Infinity"):
        return -math.inf
    raise ReplayValidationError(f"{label}: invalid bound value {raw!r}")


def aggregate_certificate(
    cert: dict[str, Any], num_cols: int
) -> tuple[dict[int, Q], Q] | None:
    if not isinstance(cert, dict):
        raise ReplayValidationError("certificate must be an object")
    scope = cert.get("cut_scope")
    if scope != "global":
        raise ReplayValidationError(f"invalid certificate cut_scope {scope!r}; only 'global' is replayable")
    rows = cert.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ReplayValidationError("certificate rows must be a non-empty list")

    coeffs: dict[int, Q] = {}
    rhs = Q(0)
    for idx, row in enumerate(rows):
        y = row.get("multiplier")
        side = row.get("side")
        is_upper = row.get("is_upper_side")
        cols = row.get("cols")
        vals = row.get("vals")
        if (
            not isinstance(y, (int, float))
            or isinstance(y, bool)
            or not math.isfinite(float(y))
            or float(y) == 0.0
        ):
            raise ReplayValidationError(f"certificate row {idx}: invalid multiplier {y!r}")
        if (
            not isinstance(side, (int, float))
            or isinstance(side, bool)
            or not math.isfinite(float(side))
        ):
            raise ReplayValidationError(f"certificate row {idx}: non-finite side {side!r}")
        if not isinstance(is_upper, bool) or is_upper != (float(y) > 0.0):
            raise ReplayValidationError(f"certificate row {idx}: multiplier sign disagrees with is_upper_side")
        if not isinstance(cols, list) or not isinstance(vals, list) or len(cols) != len(vals):
            raise ReplayValidationError(f"certificate row {idx}: cols/vals length mismatch")
        qy = Q(float(y))
        rhs += qy * Q(float(side))
        for j, c in zip(cols, vals, strict=True):
            if not isinstance(j, int) or isinstance(j, bool) or j < 0 or j >= num_cols:
                raise ReplayValidationError(f"certificate row {idx}: column index {j!r} out of range 0..{num_cols}")
            if not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(float(c)):
                raise ReplayValidationError(f"certificate row {idx}: non-finite coefficient {c!r}")
            coeffs[j] = coeffs.get(j, Q(0)) + qy * Q(float(c))

    norm = max((abs(v) for v in coeffs.values()), default=Q(0))
    if norm == 0:
        return None
    return ({j: v / norm for j, v in coeffs.items() if v != 0}, rhs / norm)


def inspect_box(
    row: tuple[dict[int, Q], Q],
    box: list[tuple[float, float]],
    int_vars: set[int],
) -> str:
    coeffs, rhs = row
    slack = rhs + SLACK_MARGIN
    for j, v in coeffs.items():
        end = box[j][1 if v < 0 else 0]
        if not math.isfinite(end):
            return "skip"
        slack -= v * Q(end)
    if slack < 0:
        return "prune"
    for j, v in coeffs.items():
        lo, hi = box[j]
        if j in int_vars and hi > lo and math.isfinite(hi - lo) and abs(v) * (Q(hi) - Q(lo)) > slack:
            return "tighten"
    return "none"


def replay_records(
    records: list[dict[str, Any]],
    *,
    keep: int | None = 4,
    expect_model_fingerprint: str | None = None,
    expect_seed: int | None = None,
    allow_incumbent_dependent: bool = False,
    trace_bytes: int = 0,
) -> ReplayReport:
    if not records:
        raise ReplayValidationError("empty replay trace")
    header = records[0]
    if header.get("kind") != "header":
        raise ReplayValidationError("first trace record must have kind='header'")
    version = header.get("schema_version")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise ReplayValidationError(
            f"unsupported schema_version {version!r} (expected {SUPPORTED_SCHEMA_VERSION})"
        )
    model_fp = header.get("model_fingerprint")
    if not isinstance(model_fp, str) or not model_fp:
        raise ReplayValidationError("header missing valid model_fingerprint")
    if expect_model_fingerprint is not None and model_fp != expect_model_fingerprint:
        raise ReplayValidationError(
            f"model_fingerprint mismatch: trace={model_fp} expected={expect_model_fingerprint}"
        )
    seed = header.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ReplayValidationError("header missing integer seed")
    if expect_seed is not None and seed != expect_seed:
        raise ReplayValidationError(f"seed mismatch: trace={seed} expected={expect_seed}")

    bank: list[tuple[dict[int, Q], Q]] = []
    active: ActiveEpoch | None = None
    prev_seq = 0

    nodes = rays = separating = later_checked = prunable = tighter = 0
    lp_iters_at_prunable = work_at_prunable = full_scan_terms = 0
    resets_restart = resets_model_change = resets_gap = skipped_incumbent_dependent = 0
    dropped_events = 0
    truncated = False
    saw_summary = False

    for line_idx, rec in enumerate(records[1:], start=2):
        kind = rec.get("kind")
        if kind == "header":
            raise ReplayValidationError(f"line {line_idx}: duplicate header record")
        seq = rec.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq <= prev_seq:
            raise ReplayValidationError(
                f"line {line_idx}: non-monotonic seq {seq!r} after {prev_seq}"
            )
        if seq != prev_seq + 1:
            bank.clear()
            resets_gap += 1
        prev_seq = seq

        if kind == "epoch":
            scope = rec.get("cut_scope")
            if scope != "global":
                raise ReplayValidationError(
                    f"line {line_idx}: invalid epoch cut_scope {scope!r}"
                )
            epoch_id = rec.get("epoch")
            reason = rec.get("reason")
            mfp = rec.get("matrix_fingerprint")
            if not isinstance(epoch_id, int) or not isinstance(mfp, str) or not mfp:
                raise ReplayValidationError(f"line {line_idx}: malformed epoch metadata")
            raw_lb = rec.get("base_lb")
            raw_ub = rec.get("base_ub")
            if not isinstance(raw_lb, list) or not isinstance(raw_ub, list) or len(raw_lb) != len(raw_ub):
                raise ReplayValidationError(f"line {line_idx}: mismatched base_lb/base_ub")
            num_cols = len(raw_lb)
            if rec.get("num_cols") != num_cols:
                raise ReplayValidationError(f"line {line_idx}: epoch num_cols mismatch")
            base_box = []
            for j, (l_raw, u_raw) in enumerate(zip(raw_lb, raw_ub, strict=True)):
                lo = parse_bound(l_raw, f"line {line_idx} base_lb[{j}]")
                hi = parse_bound(u_raw, f"line {line_idx} base_ub[{j}]")
                if lo > hi + 1e-7:
                    raise ReplayValidationError(f"line {line_idx}: invalid base box col {j}: {lo} > {hi}")
                base_box.append((lo, hi))
            raw_ints = rec.get("int_vars", [])
            if not isinstance(raw_ints, list) or any(
                not isinstance(j, int) or isinstance(j, bool) or j < 0 or j >= num_cols
                for j in raw_ints
            ):
                raise ReplayValidationError(f"line {line_idx}: invalid int_vars")

            if active is not None:
                if mfp != active.matrix_fp or reason == "model_changed":
                    resets_model_change += 1
                else:
                    resets_restart += 1
            bank.clear()
            active = ActiveEpoch(
                epoch_id=epoch_id,
                matrix_fp=mfp,
                base_box=base_box,
                int_vars=set(raw_ints),
            )

        elif kind == "node_lp":
            if active is None:
                bank.clear()
                continue
            if rec.get("cut_scope") != "global":
                raise ReplayValidationError(
                    f"line {line_idx}: invalid node_lp cut_scope {rec.get('cut_scope')!r}"
                )
            if rec.get("epoch") != active.epoch_id:
                bank.clear()
                resets_gap += 1
                active = None
                continue
            if rec.get("matrix_fingerprint") != active.matrix_fp:
                raise ReplayValidationError(
                    f"line {line_idx}: node matrix_fingerprint {rec.get('matrix_fingerprint')!r} != epoch {active.matrix_fp!r}"
                )

            box = active.base_box.copy()
            deltas = rec.get("bound_deltas", [])
            if not isinstance(deltas, list):
                raise ReplayValidationError(f"line {line_idx}: bound_deltas must be a list")
            for entry in deltas:
                if not isinstance(entry, list) or len(entry) != 3:
                    raise ReplayValidationError(f"line {line_idx}: malformed bound_delta {entry!r}")
                j, l_raw, u_raw = entry
                if not isinstance(j, int) or isinstance(j, bool) or j < 0 or j >= active.num_cols:
                    raise ReplayValidationError(f"line {line_idx}: delta col {j!r} out of range")
                lo = parse_bound(l_raw, f"line {line_idx} delta_lb[{j}]")
                hi = parse_bound(u_raw, f"line {line_idx} delta_ub[{j}]")
                if lo > hi + 1e-6:
                    raise ReplayValidationError(f"line {line_idx}: inverted node box col {j}: {lo} > {hi}")
                box[j] = (lo, hi)

            nodes += 1
            lp_status = rec.get("lp_status")
            lp_iters = int(rec.get("lp_iters", 0))
            node_work = int(rec.get("node_work", 0))

            if bank:
                later_checked += 1
                full_scan_terms += sum(len(r[0]) for r in bank)
                outcomes = {inspect_box(r, box, active.int_vars) for r in bank}
                if "prune" in outcomes:
                    if lp_status == "optimal":
                        raise ReplayValidationError(
                            f"line {line_idx}: retained proof pruned node {rec.get('node_id')} whose LP was optimal"
                        )
                    prunable += 1
                    lp_iters_at_prunable += lp_iters
                    work_at_prunable += node_work
                elif "tighten" in outcomes:
                    tighter += 1

            cert = rec.get("certificate")
            if cert is not None:
                rays += 1
                if cert.get("incumbent_dependent") and not allow_incumbent_dependent:
                    skipped_incumbent_dependent += 1
                    continue
                row = aggregate_certificate(cert, active.num_cols)
                if row is not None and inspect_box(row, box, active.int_vars) == "prune":
                    separating += 1
                    bank.append(row)
                    if keep is not None and len(bank) > keep:
                        bank.pop(0)

        elif kind == "summary":
            if rec.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
                raise ReplayValidationError(f"line {line_idx}: summary schema_version mismatch")
            dropped_events = int(rec.get("dropped_events", 0))
            truncated = bool(rec.get("truncated", False))
            saw_summary = True
        else:
            raise ReplayValidationError(f"line {line_idx}: unknown record kind {kind!r}")

    if not saw_summary and len(records) > 1:
        truncated = True

    return ReplayReport(
        instance=str(header.get("instance", "")),
        model_fingerprint=model_fp,
        schema_version=version,
        seed=seed,
        threads=int(header.get("threads", 1)),
        nodes=nodes,
        rays=rays,
        separating=separating,
        later_checked=later_checked,
        prunable=prunable,
        tighter=tighter,
        lp_iters_at_prunable=lp_iters_at_prunable,
        work_at_prunable=work_at_prunable,
        full_scan_terms=full_scan_terms,
        resets_restart=resets_restart,
        resets_model_change=resets_model_change,
        resets_gap=resets_gap,
        skipped_incumbent_dependent=skipped_incumbent_dependent,
        dropped_events=dropped_events,
        truncated=truncated,
        trace_bytes=trace_bytes,
    )


def replay_file(
    path: Path,
    *,
    keep: int | None = 4,
    expect_model_fingerprint: str | None = None,
    expect_seed: int | None = None,
    allow_incumbent_dependent: bool = False,
) -> ReplayReport:
    raw_bytes = path.read_bytes()
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReplayValidationError(f"{path}:{idx}: malformed JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ReplayValidationError(f"{path}:{idx}: record must be a JSON object")
        records.append(obj)
    return replay_records(
        records,
        keep=keep,
        expect_model_fingerprint=expect_model_fingerprint,
        expect_seed=expect_seed,
        allow_incumbent_dependent=allow_incumbent_dependent,
        trace_bytes=len(raw_bytes),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline exact rational counterfactual proof replay.")
    parser.add_argument("traces", nargs="+", type=Path, help="Replay JSONL trace file(s).")
    parser.add_argument("--keep", type=int, default=4, help="Retained proof window size (0 = unbounded).")
    parser.add_argument("--expect-model-fingerprint", default=None)
    parser.add_argument("--expect-seed", type=int, default=None)
    parser.add_argument("--allow-incumbent-dependent", action="store_true")
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    args = parser.parse_args(argv)

    keep = None if args.keep <= 0 else args.keep
    reports = [
        replay_file(
            p,
            keep=keep,
            expect_model_fingerprint=args.expect_model_fingerprint,
            expect_seed=args.expect_seed,
            allow_incumbent_dependent=args.allow_incumbent_dependent,
        )
        for p in args.traces
    ]
    if args.format == "json":
        payload = asdict(reports[0]) if len(reports) == 1 else [asdict(r) for r in reports]
        print(json.dumps(payload, indent=2))
    else:
        fields = list(asdict(reports[0]).keys())
        writer = csv.DictWriter(sys.stdout, fieldnames=fields)
        writer.writeheader()
        for r in reports:
            writer.writerow(asdict(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
