#!/usr/bin/env python3
"""Fast calibrated multi-fidelity evaluation funnel for `solver`.

Implements a 4-stage decision funnel over Tier 2 (`benchmarks/manifests/tier2_benchmark240.txt`)
using deterministic stratified ordering, fixed-work gating, paired bootstrap confidence intervals
with sequential early rejection, and 3-seed ground-truth anchor confirmation.

Subcommands:
  stratify  Generate `benchmarks/studies/tier2_stratified_order.json` from Tier 2 empirical results.
  stage0    Fast subsystem micro-gates (`--mode presolve|root|lp56`).
  stage1    Noise-free deterministic fixed-work gate on `stage1_48` (dev-opt, ~60-90s).
  stage2    Sequential timed 10s batches (24 -> 48 [-> 96]) with paired bootstrap 95% CI & early reject.
  anchor    3-seed 30s ground-truth confirmation & cross-seed noise floor on `anchor_60`.
  compare   Offline sequential replay evaluator for any two benchmark CSVs (e.g. Wave 3 vs Wave 4).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import bench_lp  # noqa: E402
import mps_permute  # noqa: E402

DEV_OPT_BIN = bench.ROOT / "target" / "dev-opt" / "edt-solver"
RELEASE_BIN = bench.RUST_SOLVER_BIN
TIER2_MANIFEST = bench.TIER_MANIFESTS[2]
STRATIFIED_ORDER_PATH = bench.BENCH_DIR / "studies" / "tier2_stratified_order.json"
DEFAULT_STRATIFY_SOURCE_CSV = (
    bench.BENCH_DIR / "results" / "latest" / "tier2_wave10_vs_rivals_10s.csv"
)
DEFAULT_STAGE1_BASELINE_CSV = bench.BENCH_DIR / "results" / "latest" / "stage1_baseline.csv"
STAGE1_DEFAULT_LP_ITERATION_LIMIT = 15000

STRATA_BUCKET_ORDER = (
    "fast_solvable",
    "rival_solvable",
    "root_lp_stuck",
    "hard_tree_has_feasible",
    "hard_tree_missing_feasible",
)

STAGE0_PRESOLVE_FIELDS = [
    "instance",
    "status",
    "wall_time_s",
    "presolve_s",
    "orig_rows",
    "orig_cols",
    "orig_nnz",
    "presolved_rows",
    "presolved_cols",
    "presolved_nnz",
    "watchdog_timeout",
    "solu_ok",
    "failed",
    "errors",
]

STAGE0_ROOT_FIELDS = [
    "instance",
    "status",
    "sense",
    "primal",
    "dual",
    "root_bound_before_cuts",
    "root_bound_after_cuts",
    "cuts_s",
    "cuts_applied",
    "lp_iters",
    "presolve_s",
    "root_lp_s",
    "wall_time_s",
    "check_ok",
    "solchecker_ok",
    "solu_ok",
    "failed",
    "errors",
]

STAGE0_LP56_FIELDS = [
    "instance",
    "solver_status",
    "solver_obj",
    "solver_iters",
    "solver_time_s",
    "solver_iters_per_s",
    "highs_status",
    "highs_obj",
    "highs_iters",
    "highs_time_s",
    "highs_iters_per_s",
    "obj_agree",
    "obj_rel_diff",
    "time_ratio_s_over_h",
]

ANCHOR_CSV_FIELDNAMES = ["seed"] + bench.CSV_FIELDNAMES
PERMUTED_CSV_FIELDNAMES = ["order_id", "input_sha256"] + bench.CSV_FIELDNAMES
ANCHOR_PERMUTED_CSV_FIELDNAMES = ["seed", "order_id", "input_sha256"] + bench.CSV_FIELDNAMES
DEFAULT_HARD_LONG_N = 24
DEFAULT_HARD_LONG_TIME_LIMIT = 300.0
STAGE2_PANELS = ("order_240", "hard_long")
ANCHOR_PANELS = ("anchor_60", "hard_long")


def parse_orders(raw: str | list[int] | tuple[int, ...]) -> list[int]:
    """Parses unique non-negative permutation order IDs while preserving order."""
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip() for tok in raw if str(tok).strip()]
    if not tokens:
        raise ValueError("--orders must specify at least one non-negative integer")
    orders: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        val = int(tok)
        if val < 0:
            raise ValueError(f"order_id must be >= 0, got {val}")
        if val not in seen:
            seen.add(val)
            orders.append(val)
    return orders


def select_hard_long_panel(order_data: dict, n: int = DEFAULT_HARD_LONG_N) -> list[str]:
    """Selects a preselected hard-instance confirmation panel in stratified family-spread order.

    Excludes `fast_solvable` and `root_lp_stuck` so long-horizon runs focus on instances where
    stronger bounding, cuts, or tree search can move the primal-dual gap or solved count.
    """
    order = list(order_data["order_240"])
    meta = order_data.get("instance_metadata") or {}
    eligible = [
        name
        for name in order
        if (meta.get(name) or {}).get("stratum") in ("rival_solvable", "hard_tree")
    ]
    if not eligible:
        eligible = order
    return eligible[: max(0, int(n))]


def _git_common_repo_root() -> Path | None:
    """Returns main repository root when running inside a git worktree."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=bench.ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common_git = Path(proc.stdout.strip())
            if not common_git.is_absolute():
                common_git = (bench.ROOT / common_git).resolve()
            else:
                common_git = common_git.resolve()
            if common_git.name == ".git":
                return common_git.parent
    except Exception:
        pass
    return None


def resolve_input_path(path: Path) -> Path:
    """Resolves an existing input path locally or via git common repo root (worktree fallback)."""
    if path.exists():
        return path
    if not path.is_absolute():
        cand = bench.ROOT / path
        if cand.exists():
            return cand
        common_root = _git_common_repo_root()
        if common_root is not None:
            fallback = common_root / path
            if fallback.exists():
                return fallback
    else:
        try:
            rel = path.resolve().relative_to(bench.ROOT.resolve())
        except ValueError:
            rel = None
        if rel is not None:
            common_root = _git_common_repo_root()
            if common_root is not None:
                fallback = common_root / rel
                if fallback.exists():
                    return fallback
    return path


def resolve_mps_paths(instance_names: list[str], jobs: int = 4) -> dict[str, Path]:
    """Resolves `.mps.gz` / `.mps` paths for Tier 2 instances using local or common cache."""
    common_root = _git_common_repo_root()
    common_cache = (common_root / "benchmarks" / "cache" / "instances") if common_root else None

    found: dict[str, Path] = {}
    missing: list[str] = []
    for name in instance_names:
        hit: Path | None = None
        for base_dir in (bench.CACHE_DIR, common_cache):
            if base_dir is None:
                continue
            for ext in (".mps.gz", ".mps"):
                cand = base_dir / f"{name}{ext}"
                if cand.exists() and cand.stat().st_size > 0:
                    hit = cand
                    break
            if hit is not None:
                break
        if hit is not None:
            found[name] = hit
        else:
            missing.append(name)

    if missing:
        tier2_paths = bench.fetch_tier(2, jobs=max(2, jobs))
        by_name = {bench.instance_name(p): p for p in tier2_paths}
        for name in missing:
            if name in by_name:
                found[name] = by_name[name]
    return found


def extract_family_prefix(name: str) -> str:
    """Extracts a rough problem family prefix from a MIPLIB instance name.

    Strips trailing digits/separators so same-family instances (e.g. `neos-*`,
    `supportcase*`, `dano3_3`/`dano3_5`, `bab2`/`bab6`, `csched007`/`csched008`)
    map to the same prefix key.
    """
    low = name.strip().lower()
    m = re.match(r"^([a-z]+)", low)
    if m and len(m.group(1)) >= 2:
        return m.group(1)
    prefix = re.split(r"[-_]", low)[0]
    stripped = re.sub(r"\d+$", "", prefix)
    return stripped if stripped else prefix


def _is_failed(r: bench.RunResult) -> bool:
    return (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or bool(r.errors)


def _is_verified_solved(r: bench.RunResult) -> bool:
    return (not _is_failed(r)) and r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")


def _has_feasible_or_infeasible_proof(r: bench.RunResult) -> bool:
    if _is_failed(r):
        return False
    return (r.primal is not None) or (r.status == "INFEASIBLE")


def _matches_solver_name(row_solver: str, expected: str) -> bool:
    if not expected:
        return True
    if bench.is_rust_solver_name(expected):
        return bench.is_rust_solver_name(row_solver)
    return row_solver == expected


def load_solver_results_csv(
    path: Path, solver_name: str = bench.RUST_SOLVER_NAME
) -> dict[str, bench.RunResult]:
    """Loads per-instance `RunResult` rows for a given solver from a benchmark CSV."""
    resolved = resolve_input_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    out: dict[str, bench.RunResult] = {}
    with resolved.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inst = (row.get("instance") or "").strip()
            sname = (row.get("solver") or bench.RUST_SOLVER_NAME).strip()
            if not inst:
                continue
            if not _matches_solver_name(sname, solver_name):
                continue
            if "solver" not in row or not row["solver"]:
                row["solver"] = solver_name or bench.RUST_SOLVER_NAME
            out[inst] = bench.csv_row_to_result(row)
    return out


def load_permuted_results_csv(
    path: Path, solver_name: str = bench.RUST_SOLVER_NAME
) -> tuple[dict[tuple[str, int], bench.RunResult], list[int], dict[tuple[str, int], str]]:
    """Loads `(instance, order_id) -> RunResult` from a single- or multi-order CSV."""
    resolved = resolve_input_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    out: dict[tuple[str, int], bench.RunResult] = {}
    hashes: dict[tuple[str, int], str] = {}
    orders: list[int] = []
    seen_orders: set[int] = set()
    with resolved.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inst = (row.get("instance") or "").strip()
            sname = (row.get("solver") or bench.RUST_SOLVER_NAME).strip()
            if not inst or not _matches_solver_name(sname, solver_name):
                continue
            oid_val = bench._parse_opt_int(row.get("order_id"))
            oid = oid_val if oid_val is not None else 0
            if oid not in seen_orders:
                seen_orders.add(oid)
                orders.append(oid)
            out[(inst, oid)] = bench.csv_row_to_result(row)
            h = (row.get("input_sha256") or "").strip()
            if h:
                hashes[(inst, oid)] = h
    return out, (orders or [0]), hashes


def write_permuted_csv_atomic(
    path: Path, rows: list[tuple[int, str, bench.RunResult]]
) -> None:
    dict_rows = []
    for order_id, input_sha256, r in rows:
        d = bench.result_to_csv_row(r)
        d["order_id"] = order_id
        d["input_sha256"] = input_sha256
        dict_rows.append(d)
    _write_dict_csv_atomic(path, PERMUTED_CSV_FIELDNAMES, dict_rows)


def load_all_solvers_csv(path: Path) -> dict[str, dict[str, bench.RunResult]]:
    """Loads `{instance: {solver: RunResult}}` from a benchmark CSV."""
    resolved = resolve_input_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    out: dict[str, dict[str, bench.RunResult]] = {}
    with resolved.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            inst = (row.get("instance") or "").strip()
            sname = (row.get("solver") or "").strip()
            if not inst or not sname:
                continue
            out.setdefault(inst, {})[sname] = bench.csv_row_to_result(row)
    return out


# =============================================================================
# 1. Deterministic Stratified Permutation & Sub-Panels (`gate.py stratify`)
# =============================================================================


def build_stratified_order(
    instance_names: list[str],
    results_by_inst: dict[str, dict[str, bench.RunResult]],
    *,
    source_manifest: str = "benchmarks/manifests/tier2_benchmark240.txt",
    source_csv: str = "benchmarks/results/latest/tier2_wave10_vs_rivals_10s.csv",
) -> dict:
    """Classifies Tier 2 instances into 4 mutually exclusive empirical strata and builds
    a deterministic proportional-quota permutation with maximal family spread.

    Strata:
      1. `fast_solvable`: verified solved by `solver` at 10s.
      2. `rival_solvable`: not solved by `solver`, verified solved by `highs` or `scip` at 10s.
      3. `root_lp_stuck`: remaining instances where `solver` stayed at `nodes <= 1` and `TIME_LIMIT`.
      4. `hard_tree`: remaining instances (sub-bucketed into `has_feasible` vs `missing_feasible`).
    """
    unique_names = sorted(dict.fromkeys(instance_names))
    buckets: dict[str, list[str]] = {b: [] for b in STRATA_BUCKET_ORDER}
    meta: dict[str, dict[str, str | None]] = {}
    lp_stuck_all: list[str] = []

    for name in unique_names:
        per_solver = results_by_inst.get(name, {})
        s = per_solver.get(bench.RUST_SOLVER_NAME) or per_solver.get("solver")
        h = per_solver.get("highs")
        sc = per_solver.get("scip")

        fam = extract_family_prefix(name)
        s_nodes = s.nodes if (s is not None and s.nodes is not None) else 0
        s_root_stuck = (s is not None) and (s_nodes <= 1) and (s.status == "TIME_LIMIT")
        if s_root_stuck:
            lp_stuck_all.append(name)

        if s is not None and _is_verified_solved(s):
            bucket = "fast_solvable"
            stratum = "fast_solvable"
            sub_stratum: str | None = None
        elif (h is not None and _is_verified_solved(h)) or (
            sc is not None and _is_verified_solved(sc)
        ):
            bucket = "rival_solvable"
            stratum = "rival_solvable"
            sub_stratum = None
        elif s_root_stuck:
            bucket = "root_lp_stuck"
            stratum = "root_lp_stuck"
            sub_stratum = None
        else:
            has_feas = (s is not None) and _has_feasible_or_infeasible_proof(s)
            bucket = "hard_tree_has_feasible" if has_feas else "hard_tree_missing_feasible"
            stratum = "hard_tree"
            sub_stratum = "has_feasible" if has_feas else "missing_feasible"

        buckets[bucket].append(name)
        meta[name] = {
            "stratum": stratum,
            "sub_stratum": sub_stratum,
            "family": fam,
        }

    total_n = len(unique_names)
    fam_total = Counter(str(meta[n]["family"]) for n in unique_names)
    bucket_sizes = {b: len(buckets[b]) for b in STRATA_BUCKET_ORDER}
    remaining = {b: list(buckets[b]) for b in STRATA_BUCKET_ORDER}
    emitted_bucket: Counter[str] = Counter()
    emitted_fam: Counter[str] = Counter()
    last_fam_pos: dict[str, int] = {}

    order: list[str] = []
    for step in range(1, total_n + 1):
        available = [b for b in STRATA_BUCKET_ORDER if remaining[b]]
        chosen_bucket = max(
            available,
            key=lambda b: (
                bucket_sizes[b] * step / total_n - emitted_bucket[b],
                -STRATA_BUCKET_ORDER.index(b),
            ),
        )

        def _inst_key(inst: str) -> tuple[float, int, str]:
            fam = str(meta[inst]["family"])
            # Proportional family surplus relative to current prefix progress (step / total_n).
            # Negative = family is due; positive = ahead of proportional share.
            surplus = emitted_fam[fam] - (step / total_n) * fam_total[fam]
            last_pos = last_fam_pos.get(fam, -10_000)
            return (round(surplus, 6), last_pos, inst)

        pick = min(remaining[chosen_bucket], key=_inst_key)
        remaining[chosen_bucket].remove(pick)
        order.append(pick)
        emitted_bucket[chosen_bucket] += 1
        pfam = str(meta[pick]["family"])
        emitted_fam[pfam] += 1
        last_fam_pos[pfam] = len(order) - 1

    # Stage 1 deterministic fixed-work panel excludes giant root-LP-stuck models (which are
    # covered by Stage 0 `lp56` and Stage 2 timed batches) so fixed-iteration sweeps stay fast
    # and never hit process watchdogs on multi-million-row bases.
    non_lp_stuck = [x for x in order if x not in lp_stuck_all]
    stage1_48 = non_lp_stuck[: min(48, len(non_lp_stuck))]

    # Anchor-60: up to 15 fast_solvable + up to 20 rival_solvable + remaining up to 60 from
    # stratified root_lp_stuck / hard_tree (preserving primal-hard + dual-hard balance & family spread).
    anchor_fast = [x for x in order if meta[x]["stratum"] == "fast_solvable"][:15]
    anchor_rival = [x for x in order if meta[x]["stratum"] == "rival_solvable"][:20]
    anchor_target = min(60, len(order))
    rem_needed = max(0, anchor_target - len(anchor_fast) - len(anchor_rival))
    anchor_hard = [
        x for x in order if meta[x]["stratum"] in ("root_lp_stuck", "hard_tree")
    ][:rem_needed]
    anchor_set = set(anchor_fast + anchor_rival + anchor_hard)
    # Keep deterministic stratified order for anchor_60 as well.
    anchor_60 = [x for x in order if x in anchor_set]

    def _summarize_prefix(items: list[str]) -> dict:
        sc = Counter(str(meta[x]["stratum"]) for x in items)
        subc = Counter(
            str(meta[x]["sub_stratum"]) for x in items if meta[x]["stratum"] == "hard_tree"
        )
        return {
            "n": len(items),
            "fast_solvable": sc.get("fast_solvable", 0),
            "rival_solvable": sc.get("rival_solvable", 0),
            "root_lp_stuck": sc.get("root_lp_stuck", 0),
            "hard_tree": sc.get("hard_tree", 0),
            "hard_tree_has_feasible": subc.get("has_feasible", 0),
            "hard_tree_missing_feasible": subc.get("missing_feasible", 0),
            "unique_families": len({str(meta[x]["family"]) for x in items}),
        }

    prefix_summary = {}
    for k in (24, 48, 96, 240):
        if k <= len(order):
            prefix_summary[str(k)] = _summarize_prefix(order[:k])
    if str(len(order)) not in prefix_summary:
        prefix_summary[str(len(order))] = _summarize_prefix(order)

    return {
        "schema_version": 1,
        "source_manifest": source_manifest,
        "source_csv": source_csv,
        "total_instances": total_n,
        "strata_counts": {
            "fast_solvable": bucket_sizes["fast_solvable"],
            "rival_solvable": bucket_sizes["rival_solvable"],
            "root_lp_stuck": bucket_sizes["root_lp_stuck"],
            "hard_tree": bucket_sizes["hard_tree_has_feasible"]
            + bucket_sizes["hard_tree_missing_feasible"],
            "hard_tree_has_feasible": bucket_sizes["hard_tree_has_feasible"],
            "hard_tree_missing_feasible": bucket_sizes["hard_tree_missing_feasible"],
            "lp_stuck_total": len(lp_stuck_all),
        },
        "prefix_summary": prefix_summary,
        "anchor_summary": _summarize_prefix(anchor_60),
        "order_240": order,
        "stage1_48": stage1_48,
        "anchor_60": anchor_60,
        "lp_stuck_56": sorted(lp_stuck_all),
        "instance_metadata": meta,
    }


def load_stratified_order(path: Path = STRATIFIED_ORDER_PATH) -> dict:
    resolved = resolve_input_path(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Stratified order file missing at {path}; run `python3 benchmarks/gate.py stratify` first."
        )
    return json.loads(resolved.read_text(encoding="utf-8"))


# =============================================================================
# 2. Paired Bootstrap & Statistical Verdict Logic (Pure & Unit-Testable)
# =============================================================================


PRIMARY_METRICS = ("pdi", "sgm_time", "gap", "cpu_time")
_SOLVED_STATUSES = frozenset({"OPTIMAL", "INFEASIBLE", "UNBOUNDED"})
_WORK_LIMIT_STATUSES = frozenset({"NODE_LIMIT", "LP_ITERATION_LIMIT", "ITERATION_LIMIT", "WORK_LIMIT"})
_UNTOUCHED_ELIGIBLE_STATUSES = _SOLVED_STATUSES | _WORK_LIMIT_STATUSES
_DET_BOUND_TOL = 1e-9
_UNTOUCHED_MIN_BASE_TIME_S = 0.05
_UNTOUCHED_SPEED_MIN_MODELS = 5


def paired_bootstrap_ci(
    deltas: list[float],
    *,
    stat: str = "mean",
    n_boot: int = 2000,
    seed: int = 2026,
    alpha: float | None = None,
    confidence: float = 0.95,
) -> dict[str, float | int | None]:
    """Computes deterministic paired bootstrap percentile confidence interval.

    `stat`: `"mean"` or `"sum"`.
    """
    eff_alpha = (1.0 - confidence) if alpha is None else float(alpha)
    if not (0.0 < eff_alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {eff_alpha}")

    n = len(deltas)
    if n == 0:
        return {"n": 0, "point": None, "ci_lo": None, "ci_hi": None}

    point = (sum(deltas) / n) if stat == "mean" else sum(deltas)
    if n == 1 or min(deltas) == max(deltas):
        return {"n": n, "point": point, "ci_lo": point, "ci_hi": point}

    rng = random.Random(seed)
    choices = rng.choices
    if stat == "mean":
        inv_n = 1.0 / n
        samples = [sum(choices(deltas, k=n)) * inv_n for _ in range(n_boot)]
    else:
        samples = [sum(choices(deltas, k=n)) for _ in range(n_boot)]

    samples.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((eff_alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - eff_alpha / 2.0) * n_boot)) - 1))
    return {
        "n": n,
        "point": point,
        "ci_lo": samples[lo_idx],
        "ci_hi": samples[hi_idx],
    }


def paired_sgm_ratio_ci(
    base_times: list[float],
    cand_times: list[float],
    *,
    shift: float = 10.0,
    n_boot: int = 2000,
    seed: int = 2026,
    alpha: float | None = None,
    confidence: float = 0.95,
) -> dict[str, float | int | None]:
    """Computes deterministic paired bootstrap CI for the shifted geometric mean ratio."""
    if len(base_times) != len(cand_times):
        raise ValueError("base_times and cand_times must have identical length")
    if shift <= 0.0:
        raise ValueError(f"shift must be positive, got {shift}")
    n = len(base_times)
    if n == 0:
        return {"n": 0, "point": None, "ci_lo": None, "ci_hi": None}

    log_ratios = [
        math.log(max(0.0, float(tc)) + shift) - math.log(max(0.0, float(tb)) + shift)
        for tb, tc in zip(base_times, cand_times)
    ]
    log_ci = paired_bootstrap_ci(
        log_ratios,
        stat="mean",
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        confidence=confidence,
    )
    return {
        "n": n,
        "point": math.exp(float(log_ci["point"])),
        "ci_lo": math.exp(float(log_ci["ci_lo"])),
        "ci_hi": math.exp(float(log_ci["ci_hi"])),
    }


def _opt_float_close(a: float | None, b: float | None, tol: float = _DET_BOUND_TOL) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return abs(float(a) - float(b)) <= tol


def _presolve_dims_differ(base: bench.RunResult, cand: bench.RunResult) -> bool:
    for attr in ("presolved_rows", "presolved_cols", "presolved_nnz"):
        bv = getattr(base, attr)
        cv = getattr(cand, attr)
        if (bv is not None or cv is not None) and bv != cv:
            return True
    return False


def _root_bounds_differ(
    base: bench.RunResult, cand: bench.RunResult, tol: float = _DET_BOUND_TOL
) -> bool:
    return (not _opt_float_close(base.root_lp_bound, cand.root_lp_bound, tol)) or (
        not _opt_float_close(base.root_bound_after_cuts, cand.root_bound_after_cuts, tol)
    )


def classify_det_pair(
    base: bench.RunResult,
    cand: bench.RunResult,
    time_limit_s: float = 10.0,
) -> tuple[str, str | None]:
    """Classifies a paired run as `("untouched", None)` or `("changed", first_divergence)`."""
    del time_limit_s
    if _presolve_dims_differ(base, cand):
        return ("changed", "presolve")
    if _root_bounds_differ(base, cand):
        return ("changed", "root")

    work_ok = base.nodes == cand.nodes and base.lp_iters == cand.lp_iters
    if base.status in _WORK_LIMIT_STATUSES:
        work_ok = work_ok and (base.nodes is not None) and (base.lp_iters is not None)

    if (
        (not _is_failed(base))
        and (not _is_failed(cand))
        and base.status == cand.status
        and base.status in _UNTOUCHED_ELIGIBLE_STATUSES
        and work_ok
        and _opt_float_close(base.primal, cand.primal)
        and _opt_float_close(base.dual, cand.dual)
    ):
        return ("untouched", None)

    return ("changed", "tree")


def _summarize_unsolved_bounds(
    paired_rows: list[tuple[bench.RunResult, bench.RunResult, str]],
    *,
    collapse_untouched: bool = False,
) -> dict[str, int | float | None]:
    common_unsolved = 0
    primal_better = 0
    primal_worse = 0
    dual_better = 0
    dual_worse = 0
    unsolved_gap_deltas: list[float] = []

    for b, c, pair_kind in paired_rows:
        if _is_failed(b) or _is_failed(c):
            continue
        if _is_verified_solved(b) or _is_verified_solved(c):
            continue
        common_unsolved += 1

        s = bench.normalize_obj_sense(c.sense or b.sense)
        b_has_p = b.primal is not None and math.isfinite(b.primal)
        c_has_p = c.primal is not None and math.isfinite(c.primal)
        if c_has_p and not b_has_p:
            primal_better += 1
        elif b_has_p and not c_has_p:
            primal_worse += 1
        elif b_has_p and c_has_p:
            tol = 1e-6 * max(1.0, abs(float(b.primal)), abs(float(c.primal)))
            if s == "max":
                if float(c.primal) > float(b.primal) + tol:
                    primal_better += 1
                elif float(c.primal) < float(b.primal) - tol:
                    primal_worse += 1
            else:
                if float(c.primal) < float(b.primal) - tol:
                    primal_better += 1
                elif float(c.primal) > float(b.primal) + tol:
                    primal_worse += 1

        b_has_d = b.dual is not None and math.isfinite(b.dual)
        c_has_d = c.dual is not None and math.isfinite(c.dual)
        if c_has_d and not b_has_d:
            dual_better += 1
        elif b_has_d and not c_has_d:
            dual_worse += 1
        elif b_has_d and c_has_d:
            tol = 1e-6 * max(1.0, abs(float(b.dual)), abs(float(c.dual)))
            if s == "max":
                if float(c.dual) < float(b.dual) - tol:
                    dual_better += 1
                elif float(c.dual) > float(b.dual) + tol:
                    dual_worse += 1
            else:
                if float(c.dual) > float(b.dual) + tol:
                    dual_better += 1
                elif float(c.dual) < float(b.dual) - tol:
                    dual_worse += 1

        if (
            b.gap_pct is not None
            and c.gap_pct is not None
            and math.isfinite(b.gap_pct)
            and math.isfinite(c.gap_pct)
        ):
            if collapse_untouched and pair_kind == "untouched":
                unsolved_gap_deltas.append(0.0)
            else:
                unsolved_gap_deltas.append(float(c.gap_pct) - float(b.gap_pct))

    return {
        "common_unsolved": common_unsolved,
        "primal_better": primal_better,
        "primal_worse": primal_worse,
        "dual_better": dual_better,
        "dual_worse": dual_worse,
        "mean_gap_delta_pp": (
            (sum(unsolved_gap_deltas) / len(unsolved_gap_deltas)) if unsolved_gap_deltas else None
        ),
    }


def _effective_gap(r: bench.RunResult) -> float | None:
    if _is_verified_solved(r):
        return 0.0
    if r.gap_pct is not None and math.isfinite(r.gap_pct):
        return float(r.gap_pct)
    return None


def evaluate_stage1_verdict(
    baseline_map: dict[str, bench.RunResult],
    candidate_map: dict[str, bench.RunResult],
    instances: list[str] | None = None,
) -> dict:
    """Computes exact paired Stage 1 metrics and emits `PASS` or `REJECT`."""
    if instances is None:
        paired_names = sorted(set(baseline_map.keys()) & set(candidate_map.keys()))
        cand_only = sorted(candidate_map.keys())
    else:
        paired_names = [x for x in instances if x in baseline_map and x in candidate_map]
        cand_only = [x for x in instances if x in candidate_map]

    cand_failures = sum(1 for x in cand_only if _is_failed(candidate_map[x]))
    base_failures = sum(1 for x in paired_names if _is_failed(baseline_map[x]))

    base_solved = sum(1 for x in paired_names if _is_verified_solved(baseline_map[x]))
    cand_solved = sum(1 for x in paired_names if _is_verified_solved(candidate_map[x]))
    solved_delta = cand_solved - base_solved

    base_feas = sum(
        1 for x in paired_names if _has_feasible_or_infeasible_proof(baseline_map[x])
    )
    cand_feas = sum(
        1 for x in paired_names if _has_feasible_or_infeasible_proof(candidate_map[x])
    )
    feasible_delta = cand_feas - base_feas

    common_gap_deltas: list[float] = []
    pre_base_sum = 0.0
    pre_cand_sum = 0.0
    nodes_base: list[float] = []
    nodes_cand: list[float] = []
    improved_count = 0
    regressed_count = 0

    for x in paired_names:
        b = baseline_map[x]
        c = candidate_map[x]
        b_sol = _is_verified_solved(b)
        c_sol = _is_verified_solved(c)

        if (
            (not b_sol)
            and (not c_sol)
            and b.gap_pct is not None
            and c.gap_pct is not None
            and math.isfinite(b.gap_pct)
            and math.isfinite(c.gap_pct)
        ):
            common_gap_deltas.append(float(c.gap_pct) - float(b.gap_pct))

        if b.presolve_s is not None and c.presolve_s is not None:
            pre_base_sum += max(0.0, float(b.presolve_s))
            pre_cand_sum += max(0.0, float(c.presolve_s))

        if b.nodes is not None and c.nodes is not None:
            nodes_base.append(float(max(0, b.nodes)))
            nodes_cand.append(float(max(0, c.nodes)))

        # Per-instance >1pp gap / feasibility / solved win/loss classification
        b_feas = _has_feasible_or_infeasible_proof(b)
        c_feas = _has_feasible_or_infeasible_proof(c)
        if (c_sol and not b_sol) or (c_feas and not b_feas):
            improved_count += 1
        elif (b_sol and not c_sol) or (b_feas and not c_feas):
            regressed_count += 1
        else:
            bg = _effective_gap(b)
            cg = _effective_gap(c)
            if bg is not None and cg is not None:
                diff = cg - bg
                if diff < -1.0:
                    improved_count += 1
                elif diff > 1.0:
                    regressed_count += 1

    common_gap_delta_pp = (
        (sum(common_gap_deltas) / len(common_gap_deltas)) if common_gap_deltas else None
    )
    median_gap_delta_pp = statistics.median(common_gap_deltas) if common_gap_deltas else None
    presolve_ratio = (pre_cand_sum / pre_base_sum) if pre_base_sum > 1e-6 else 1.0

    sgm_nodes_b = bench.shifted_geom_mean(nodes_base, shift=100.0) if nodes_base else 0.0
    sgm_nodes_c = bench.shifted_geom_mean(nodes_cand, shift=100.0) if nodes_cand else 0.0
    nodes_sgm_ratio = (
        ((sgm_nodes_c + 100.0) / (sgm_nodes_b + 100.0)) if nodes_base else 1.0
    )

    reasons: list[str] = []
    warnings: list[str] = []
    if cand_failures > 0:
        reasons.append(f"candidate_failures={cand_failures}")
    if feasible_delta <= -2:
        reasons.append(f"feasible_delta={feasible_delta:+d} (<= -2)")
    if solved_delta <= -2:
        reasons.append(f"solved_delta={solved_delta:+d} (<= -2)")
    if presolve_ratio > 1.15:
        warnings.append(f"presolve_ratio={presolve_ratio:.3f}x (> 1.15x, wall-clock advisory)")
    if (
        common_gap_delta_pp is not None
        and common_gap_delta_pp > 1.0
        and regressed_count > improved_count
    ):
        reasons.append(
            f"common_gap_delta={common_gap_delta_pp:+.2f}pp (> +1.0pp) "
            f"with regressed={regressed_count} > improved={improved_count}"
        )

    verdict = "REJECT" if reasons else "PASS"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warnings,
        "paired_n": len(paired_names),
        "candidate_failures": cand_failures,
        "baseline_failures": base_failures,
        "baseline_solved": base_solved,
        "candidate_solved": cand_solved,
        "solved_delta": solved_delta,
        "baseline_feasible": base_feas,
        "candidate_feasible": cand_feas,
        "feasible_delta": feasible_delta,
        "common_gap_n": len(common_gap_deltas),
        "common_gap_delta_pp": common_gap_delta_pp,
        "median_gap_delta_pp": median_gap_delta_pp,
        "presolve_base_s": pre_base_sum,
        "presolve_cand_s": pre_cand_sum,
        "presolve_ratio": presolve_ratio,
        "nodes_sgm_base": sgm_nodes_b,
        "nodes_sgm_cand": sgm_nodes_c,
        "nodes_sgm_ratio": nodes_sgm_ratio,
        "improved_count": improved_count,
        "regressed_count": regressed_count,
    }


@dataclass
class _OrderAccumulator:
    n_paired: int = 0
    candidate_failures: int = 0
    delta_solved: int = 0
    delta_feasible: int = 0
    pdi_deltas: list[float] = field(default_factory=list)
    gap_deltas: list[float] = field(default_factory=list)
    base_times: list[float] = field(default_factory=list)
    cand_times: list[float] = field(default_factory=list)


def evaluate_stage2_batch(
    baseline_map: dict[str, bench.RunResult],
    candidate_map: dict[str, bench.RunResult],
    instances: list[str],
    *,
    time_limit: float = 10.0,
    is_final_batch: bool = False,
    allow_accept: bool = False,
    n_boot: int = 2000,
    boot_seed: int = 2026,
    primary_metric: str = "pdi",
    num_looks: int = 1,
    collapse_untouched: bool = False,
) -> dict:
    """Computes paired Stage 2 metrics with alpha-adjusted bootstrap CIs and emits a verdict."""
    return evaluate_stage2_permuted_batch(
        {(k, 0): v for k, v in baseline_map.items()},
        {(k, 0): v for k, v in candidate_map.items()},
        instances,
        [0],
        time_limit=time_limit,
        is_final_batch=is_final_batch,
        allow_accept=allow_accept,
        n_boot=n_boot,
        boot_seed=boot_seed,
        primary_metric=primary_metric,
        num_looks=num_looks,
        collapse_untouched=collapse_untouched,
    )


def replay_sequential_batches(
    baseline_map: dict[str, bench.RunResult],
    candidate_map: dict[str, bench.RunResult],
    order: list[str],
    *,
    batch_sizes: tuple[int, ...] = (24, 48, 96, 240),
    time_limit: float = 10.0,
    n_boot: int = 2000,
    boot_seed: int = 2026,
    primary_metric: str = "pdi",
    collapse_untouched: bool = False,
) -> dict:
    """Replays the Stage 2 sequential decision funnel across `batch_sizes` on existing CSVs."""
    return replay_sequential_permuted_batches(
        {(k, 0): v for k, v in baseline_map.items()},
        {(k, 0): v for k, v in candidate_map.items()},
        order,
        [0],
        batch_sizes=batch_sizes,
        time_limit=time_limit,
        n_boot=n_boot,
        boot_seed=boot_seed,
        primary_metric=primary_metric,
        collapse_untouched=collapse_untouched,
    )


def _audit_time_s(r: bench.RunResult) -> float:
    if r.cpu_time_s is not None and math.isfinite(r.cpu_time_s):
        return max(0.0, float(r.cpu_time_s))
    return max(0.0, float(r.wall_time_s))


def _extract_profiler_times(raw_json_path: str | None) -> dict[str, float]:
    if not raw_json_path:
        return {}
    p = resolve_input_path(Path(raw_json_path))
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    tel = data.get("telemetry")
    if not isinstance(tel, dict):
        return {}
    prof = tel.get("profiler")
    if not isinstance(prof, dict):
        return {}
    if isinstance(prof.get("components"), dict):
        prof = prof["components"]
    elif isinstance(prof.get("entries"), dict):
        prof = prof["entries"]
    out: dict[str, float] = {}
    for comp, val in prof.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            if math.isfinite(fv) and fv >= 0.0:
                out[str(comp)] = fv
        elif isinstance(val, dict):
            for key in ("time_s", "exclusive_s", "total_s", "wall_s", "cpu_s"):
                v = val.get(key)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fv = float(v)
                    if math.isfinite(fv) and fv >= 0.0:
                        out[str(comp)] = fv
                        break
    return out


def _aggregate_profiler_deltas(
    json_pairs: list[tuple[str | None, str | None]],
) -> tuple[dict[str, dict[str, float | None]], list[str], list[str]]:
    base_sums: dict[str, float] = {}
    cand_sums: dict[str, float] = {}
    for bp, cp in json_pairs:
        if not bp or not cp:
            continue
        b_prof = _extract_profiler_times(bp)
        c_prof = _extract_profiler_times(cp)
        if not b_prof and not c_prof:
            continue
        for comp in set(b_prof.keys()) | set(c_prof.keys()):
            base_sums[comp] = base_sums.get(comp, 0.0) + b_prof.get(comp, 0.0)
            cand_sums[comp] = cand_sums.get(comp, 0.0) + c_prof.get(comp, 0.0)

    deltas: dict[str, dict[str, float | None]] = {}
    regressed: list[tuple[float, str]] = []
    improved: list[tuple[float, str]] = []
    for comp in sorted(base_sums.keys()):
        bs = base_sums[comp]
        cs = cand_sums[comp]
        ds = cs - bs
        ratio: float | None = (cs / bs) if bs > 1e-6 else (None if cs > 1e-6 else 1.0)
        deltas[comp] = {"base_s": bs, "cand_s": cs, "delta_s": ds, "ratio": ratio}
        if ds > 0.005 and (ratio is None or ratio > 1.05):
            r_txt = f"{ratio:.2f}x" if ratio is not None else "new"
            regressed.append((ds, f"{comp}: {r_txt} ({ds:+.3f}s)"))
        elif ds < -0.005 and ratio is not None and ratio < 0.95:
            improved.append((ds, f"{comp}: {ratio:.2f}x ({ds:+.3f}s)"))

    regressed.sort(key=lambda item: (-item[0], item[1]))
    improved.sort(key=lambda item: (item[0], item[1]))
    return (
        deltas,
        [label for _, label in regressed[:3]],
        [label for _, label in improved[:3]],
    )


def evaluate_stage2_permuted_batch(
    baseline_map: dict[tuple[str, int], bench.RunResult],
    candidate_map: dict[tuple[str, int], bench.RunResult],
    instances: list[str],
    orders: list[int],
    *,
    time_limit: float = 10.0,
    is_final_batch: bool = False,
    allow_accept: bool = False,
    n_boot: int = 2000,
    boot_seed: int = 2026,
    primary_metric: str = "pdi",
    num_looks: int = 1,
    collapse_untouched: bool = False,
) -> dict:
    """Aggregates paired deltas across permutations within each model before bootstrapping."""
    if primary_metric not in PRIMARY_METRICS:
        raise ValueError(
            f"Unsupported primary_metric '{primary_metric}'; expected one of {PRIMARY_METRICS}"
        )
    if not orders:
        raise ValueError("orders must be non-empty")

    looks = max(1, int(num_looks))
    conf = 1.0 - (0.05 / looks)
    conf_label = f"{conf * 100.0:g}%"
    sgm_shift = 10.0

    cand_failures = 0
    base_failures = 0
    for x in instances:
        for oid in orders:
            if (x, oid) in candidate_map and _is_failed(candidate_map[(x, oid)]):
                cand_failures += 1
            if (x, oid) in baseline_map and (x, oid) in candidate_map and _is_failed(baseline_map[(x, oid)]):
                base_failures += 1

    pdi_deltas: list[float] = []
    gap_deltas: list[float] = []
    feas_deltas: list[float] = []
    solved_deltas: list[float] = []
    presolve_deltas: list[float] = []
    log_time_ratios: list[float] = []
    untouched_log_cpu_ratios: list[float] = []
    all_log_cpu_ratios: list[float] = []
    untouched_json_pairs: list[tuple[str | None, str | None]] = []
    all_base_times: list[float] = []
    all_cand_times: list[float] = []
    changed_base_times: list[float] = []
    changed_cand_times: list[float] = []
    classified_pairs: list[tuple[bench.RunResult, bench.RunResult, str]] = []
    n_untouched = 0
    n_changed = 0
    divergence_counts: dict[str, int] = {"presolve": 0, "root": 0, "tree": 0}
    pre_base_sum = 0.0
    pre_cand_sum = 0.0
    paired_models = 0
    paired_order_rows = 0
    base_solved_sum = 0.0
    cand_solved_sum = 0.0
    base_feas_sum = 0.0
    cand_feas_sum = 0.0

    per_order_acc: dict[int, _OrderAccumulator] = {oid: _OrderAccumulator() for oid in orders}
    for x in instances:
        for oid in orders:
            if (x, oid) in candidate_map and _is_failed(candidate_map[(x, oid)]):
                per_order_acc[oid].candidate_failures += 1

    for x in instances:
        m_orders = [oid for oid in orders if (x, oid) in baseline_map and (x, oid) in candidate_map]
        if not m_orders:
            continue
        paired_models += 1
        m_solved: list[float] = []
        m_feas: list[float] = []
        m_base_sol: list[float] = []
        m_cand_sol: list[float] = []
        m_base_feas: list[float] = []
        m_cand_feas: list[float] = []
        m_pdi: list[float] = []
        m_gap: list[float] = []
        m_pre: list[float] = []
        m_log_tr: list[float] = []
        m_untouched_log_cpu: list[float] = []
        m_all_log_cpu: list[float] = []

        for oid in m_orders:
            paired_order_rows += 1
            b = baseline_map[(x, oid)]
            c = candidate_map[(x, oid)]
            pair_kind, div_where = classify_det_pair(b, c, time_limit_s=time_limit)
            classified_pairs.append((b, c, pair_kind))
            tb_cpu = _audit_time_s(b)
            tc_cpu = _audit_time_s(c)
            if tb_cpu >= _UNTOUCHED_MIN_BASE_TIME_S:
                m_all_log_cpu.append(math.log(max(tc_cpu, 1e-6)) - math.log(tb_cpu))
            if pair_kind == "untouched":
                n_untouched += 1
                if tb_cpu >= _UNTOUCHED_MIN_BASE_TIME_S:
                    m_untouched_log_cpu.append(math.log(max(tc_cpu, 1e-6)) - math.log(tb_cpu))
                    untouched_json_pairs.append((b.raw_json_path, c.raw_json_path))
            else:
                n_changed += 1
                if div_where in divergence_counts:
                    divergence_counts[div_where] += 1

            b_sol = _is_verified_solved(b)
            c_sol = _is_verified_solved(c)
            b_feas = _has_feasible_or_infeasible_proof(b)
            c_feas = _has_feasible_or_infeasible_proof(c)

            ds = int(c_sol) - int(b_sol)
            df = int(c_feas) - int(b_feas)
            m_solved.append(float(ds))
            m_feas.append(float(df))
            m_base_sol.append(float(int(b_sol)))
            m_cand_sol.append(float(int(c_sol)))
            m_base_feas.append(float(int(b_feas)))
            m_cand_feas.append(float(int(c_feas)))

            oa = per_order_acc[oid]
            oa.n_paired += 1
            oa.delta_solved += ds
            oa.delta_feasible += df

            tb = min(b.wall_time_s, time_limit) if b_sol else time_limit
            tc = min(c.wall_time_s, time_limit) if c_sol else time_limit
            if pair_kind == "changed":
                changed_base_times.append(tb)
                changed_cand_times.append(tc)
            elif collapse_untouched:
                m_t = math.sqrt((max(0.0, tb) + sgm_shift) * (max(0.0, tc) + sgm_shift)) - sgm_shift
                tb = m_t
                tc = m_t
            all_base_times.append(tb)
            all_cand_times.append(tc)
            oa.base_times.append(tb)
            oa.cand_times.append(tc)
            m_log_tr.append(
                math.log(max(0.0, float(tc)) + sgm_shift) - math.log(max(0.0, float(tb)) + sgm_shift)
            )

            if b.primal_dual_integral is not None and c.primal_dual_integral is not None:
                pd = (
                    0.0
                    if (collapse_untouched and pair_kind == "untouched")
                    else float(c.primal_dual_integral) - float(b.primal_dual_integral)
                )
                m_pdi.append(pd)
                oa.pdi_deltas.append(pd)

            if (
                (not b_sol)
                and (not c_sol)
                and b.gap_pct is not None
                and c.gap_pct is not None
                and math.isfinite(b.gap_pct)
                and math.isfinite(c.gap_pct)
            ):
                gd = (
                    0.0
                    if (collapse_untouched and pair_kind == "untouched")
                    else float(c.gap_pct) - float(b.gap_pct)
                )
                m_gap.append(gd)
                oa.gap_deltas.append(gd)

            if b.presolve_s is not None and c.presolve_s is not None:
                pb = max(0.0, float(b.presolve_s))
                pc = max(0.0, float(c.presolve_s))
                pre_base_sum += pb
                pre_cand_sum += pc
                m_pre.append(pc - pb)

        inv_k = 1.0 / len(m_orders)
        solved_deltas.append(sum(m_solved) * inv_k)
        feas_deltas.append(sum(m_feas) * inv_k)
        base_solved_sum += sum(m_base_sol) * inv_k
        cand_solved_sum += sum(m_cand_sol) * inv_k
        base_feas_sum += sum(m_base_feas) * inv_k
        cand_feas_sum += sum(m_cand_feas) * inv_k
        log_time_ratios.append(sum(m_log_tr) * inv_k)
        if m_pdi:
            pdi_deltas.append(sum(m_pdi) / len(m_pdi))
        if m_gap:
            gap_deltas.append(sum(m_gap) / len(m_gap))
        if m_pre:
            presolve_deltas.append(sum(m_pre) / len(m_pre))
        if m_untouched_log_cpu:
            untouched_log_cpu_ratios.append(sum(m_untouched_log_cpu) / len(m_untouched_log_cpu))
        if m_all_log_cpu:
            all_log_cpu_ratios.append(sum(m_all_log_cpu) / len(m_all_log_cpu))

    ci_pdi = paired_bootstrap_ci(
        pdi_deltas, stat="mean", n_boot=n_boot, seed=boot_seed + 1, confidence=conf
    )
    ci_gap = paired_bootstrap_ci(
        gap_deltas, stat="mean", n_boot=n_boot, seed=boot_seed + 2, confidence=conf
    )
    ci_feas = paired_bootstrap_ci(
        feas_deltas, stat="sum", n_boot=n_boot, seed=boot_seed + 3, confidence=conf
    )
    ci_solved = paired_bootstrap_ci(
        solved_deltas, stat="sum", n_boot=n_boot, seed=boot_seed + 4, confidence=conf
    )
    ci_pre = paired_bootstrap_ci(
        presolve_deltas, stat="mean", n_boot=n_boot, seed=boot_seed + 5, confidence=conf
    )
    if log_time_ratios:
        log_ci = paired_bootstrap_ci(
            log_time_ratios, stat="mean", n_boot=n_boot, seed=boot_seed + 6, confidence=conf
        )
        ci_sgm_ratio: dict[str, float | int | None] = {
            "n": log_ci["n"],
            "point": math.exp(float(log_ci["point"])),
            "ci_lo": math.exp(float(log_ci["ci_lo"])),
            "ci_hi": math.exp(float(log_ci["ci_hi"])),
        }
    else:
        ci_sgm_ratio = {"n": 0, "point": None, "ci_lo": None, "ci_hi": None}

    if untouched_log_cpu_ratios:
        u_log_ci = paired_bootstrap_ci(
            untouched_log_cpu_ratios, stat="mean", n_boot=n_boot, seed=boot_seed + 7, confidence=conf
        )
        ci_untouched_cpu_ratio: dict[str, float | int | None] = {
            "n": u_log_ci["n"],
            "point": math.exp(float(u_log_ci["point"])),
            "ci_lo": math.exp(float(u_log_ci["ci_lo"])),
            "ci_hi": math.exp(float(u_log_ci["ci_hi"])),
        }
        untouched_cpu_ratio: float | None = float(ci_untouched_cpu_ratio["point"])
    else:
        ci_untouched_cpu_ratio = {"n": 0, "point": None, "ci_lo": None, "ci_hi": None}
        untouched_cpu_ratio = None

    if all_log_cpu_ratios:
        a_log_ci = paired_bootstrap_ci(
            all_log_cpu_ratios, stat="mean", n_boot=n_boot, seed=boot_seed + 8, confidence=conf
        )
        ci_cpu_ratio: dict[str, float | int | None] = {
            "n": a_log_ci["n"],
            "point": math.exp(float(a_log_ci["point"])),
            "ci_lo": math.exp(float(a_log_ci["ci_lo"])),
            "ci_hi": math.exp(float(a_log_ci["ci_hi"])),
        }
    else:
        ci_cpu_ratio = {"n": 0, "point": None, "ci_lo": None, "ci_hi": None}

    untouched_profiler_deltas, top_regressed_components, top_improved_components = (
        _aggregate_profiler_deltas(untouched_json_pairs)
    )

    delta_solved_mean = sum(solved_deltas)
    delta_feasible_mean = sum(feas_deltas)
    delta_solved = int(round(delta_solved_mean))
    delta_feasible = int(round(delta_feasible_mean))

    sgm_base = bench.shifted_geom_mean(all_base_times, shift=sgm_shift) if all_base_times else 0.0
    sgm_cand = bench.shifted_geom_mean(all_cand_times, shift=sgm_shift) if all_cand_times else 0.0
    sgm_ratio = (
        float(ci_sgm_ratio["point"])
        if ci_sgm_ratio["point"] is not None
        else (((sgm_cand + sgm_shift) / (sgm_base + sgm_shift)) if all_base_times else 1.0)
    )
    if changed_base_times:
        sgm_base_ch = bench.shifted_geom_mean(changed_base_times, shift=sgm_shift)
        sgm_cand_ch = bench.shifted_geom_mean(changed_cand_times, shift=sgm_shift)
        sgm_ratio_changed: float | None = (sgm_cand_ch + sgm_shift) / (sgm_base_ch + sgm_shift)
    else:
        sgm_ratio_changed = None
    presolve_ratio = (pre_cand_sum / pre_base_sum) if pre_base_sum > 0.1 else 1.0
    unsolved_bounds = _summarize_unsolved_bounds(
        classified_pairs, collapse_untouched=collapse_untouched
    )

    per_order: dict[int, dict[str, float | int | None]] = {}
    for oid in orders:
        oa = per_order_acc[oid]
        if oa.base_times:
            ob = bench.shifted_geom_mean(oa.base_times, shift=sgm_shift)
            oc = bench.shifted_geom_mean(oa.cand_times, shift=sgm_shift)
            o_ratio = (oc + sgm_shift) / (ob + sgm_shift)
        else:
            o_ratio = 1.0
        per_order[oid] = {
            "n_paired": oa.n_paired,
            "candidate_failures": oa.candidate_failures,
            "delta_solved": oa.delta_solved,
            "delta_feasible": oa.delta_feasible,
            "mean_delta_pdi": (sum(oa.pdi_deltas) / len(oa.pdi_deltas)) if oa.pdi_deltas else None,
            "mean_delta_gap_pp": (sum(oa.gap_deltas) / len(oa.gap_deltas)) if oa.gap_deltas else None,
            "sgm_time_ratio": o_ratio,
        }

    reject_reasons: list[str] = []
    if cand_failures > 0:
        reject_reasons.append(f"candidate_failures={cand_failures}")
    if delta_feasible_mean <= -2.0 + 1e-12:
        df_txt = f"{delta_feasible:+d}" if len(orders) == 1 else f"{delta_feasible_mean:+.2f}"
        reject_reasons.append(f"delta_feasible={df_txt} (<= -2)")
    if delta_solved_mean <= -2.0 + 1e-12:
        ds_txt = f"{delta_solved:+d}" if len(orders) == 1 else f"{delta_solved_mean:+.2f}"
        reject_reasons.append(f"delta_solved={ds_txt} (<= -2)")
    if ci_pdi["ci_lo"] is not None and float(ci_pdi["ci_lo"]) > 0.0:
        reject_reasons.append(
            f"delta_pdi {conf_label} CI strictly worse: [{ci_pdi['ci_lo']:+.4f}, {ci_pdi['ci_hi']:+.4f}]"
        )
    if ci_gap["ci_lo"] is not None and float(ci_gap["ci_lo"]) > 0.0:
        reject_reasons.append(
            f"delta_gap_pp {conf_label} CI strictly worse: [{ci_gap['ci_lo']:+.2f}, {ci_gap['ci_hi']:+.2f}]"
        )
    if (
        primary_metric == "sgm_time"
        and ci_sgm_ratio["ci_lo"] is not None
        and float(ci_sgm_ratio["ci_lo"]) > 1.0
    ):
        reject_reasons.append(
            f"sgm_time_ratio {conf_label} CI strictly worse: "
            f"[{ci_sgm_ratio['ci_lo']:.4f}, {ci_sgm_ratio['ci_hi']:.4f}]"
        )
    if presolve_ratio > 1.20:
        reject_reasons.append(
            f"presolve_s regressed {(presolve_ratio - 1.0) * 100.0:+.1f}% "
            f"({pre_base_sum:.2f}s -> {pre_cand_sum:.2f}s, > 20%)"
        )
    if (
        ci_untouched_cpu_ratio["n"] >= _UNTOUCHED_SPEED_MIN_MODELS
        and untouched_cpu_ratio is not None
        and ci_untouched_cpu_ratio["ci_lo"] is not None
        and untouched_cpu_ratio > 1.05
        and float(ci_untouched_cpu_ratio["ci_lo"]) > 1.05
    ):
        comp_note = (
            f" [top regressed: {', '.join(top_regressed_components)}]"
            if top_regressed_components
            else ""
        )
        reject_reasons.append(
            f"untouched_cpu_ratio {conf_label} CI regressed >5%: "
            f"{untouched_cpu_ratio:.3f}x [{ci_untouched_cpu_ratio['ci_lo']:.3f}, "
            f"{ci_untouched_cpu_ratio['ci_hi']:.3f}] (n={ci_untouched_cpu_ratio['n']}){comp_note}"
        )

    accept_wins: list[str] = []
    if reject_reasons:
        verdict = "EARLY_REJECT"
        reasons = reject_reasons
    elif allow_accept:
        pdi_pt = float(ci_pdi["point"]) if ci_pdi["point"] is not None else 0.0
        gap_pt = float(ci_gap["point"]) if ci_gap["point"] is not None else 0.0
        no_contradiction = (
            delta_feasible_mean >= -1e-12
            and delta_solved_mean >= -1e-12
            and presolve_ratio <= 1.20
            and pdi_pt <= 0.05
            and gap_pt <= 1.0
            and sgm_ratio <= 1.02
            and (
                untouched_cpu_ratio is None
                or ci_untouched_cpu_ratio["n"] < _UNTOUCHED_SPEED_MIN_MODELS
                or untouched_cpu_ratio <= 1.05
            )
        )
        if no_contradiction:
            if primary_metric == "pdi":
                if ci_pdi["ci_hi"] is not None and float(ci_pdi["ci_hi"]) < 0.0:
                    accept_wins.append(
                        f"delta_pdi {conf_label} CI strictly better: "
                        f"[{ci_pdi['ci_lo']:+.4f}, {ci_pdi['ci_hi']:+.4f}]"
                    )
            elif primary_metric == "gap":
                if ci_gap["ci_hi"] is not None and float(ci_gap["ci_hi"]) < 0.0:
                    accept_wins.append(
                        f"delta_gap_pp {conf_label} CI strictly better: "
                        f"[{ci_gap['ci_lo']:+.2f}, {ci_gap['ci_hi']:+.2f}]"
                    )
            elif primary_metric == "sgm_time":
                if ci_sgm_ratio["ci_hi"] is not None and float(ci_sgm_ratio["ci_hi"]) < 1.0:
                    accept_wins.append(
                        f"sgm_time_ratio {conf_label} CI strictly better: "
                        f"[{ci_sgm_ratio['ci_lo']:.4f}, {ci_sgm_ratio['ci_hi']:.4f}]"
                    )
            elif primary_metric == "cpu_time":
                if (
                    n_changed == 0
                    and ci_untouched_cpu_ratio["n"] >= _UNTOUCHED_SPEED_MIN_MODELS
                    and ci_untouched_cpu_ratio["ci_hi"] is not None
                    and float(ci_untouched_cpu_ratio["ci_hi"]) < 0.98
                ):
                    imp_note = (
                        f" [top improved: {', '.join(top_improved_components)}]"
                        if top_improved_components
                        else ""
                    )
                    accept_wins.append(
                        f"untouched_cpu_ratio {conf_label} CI strictly faster (<0.98x): "
                        f"{untouched_cpu_ratio:.3f}x [{ci_untouched_cpu_ratio['ci_lo']:.3f}, "
                        f"{ci_untouched_cpu_ratio['ci_hi']:.3f}]{imp_note}"
                    )
                elif (
                    n_changed > 0
                    and ci_cpu_ratio["n"] >= _UNTOUCHED_SPEED_MIN_MODELS
                    and ci_cpu_ratio["ci_hi"] is not None
                    and float(ci_cpu_ratio["ci_hi"]) < 0.98
                ):
                    accept_wins.append(
                        f"cpu_time_ratio {conf_label} CI strictly faster (<0.98x): "
                        f"{ci_cpu_ratio['point']:.3f}x [{ci_cpu_ratio['ci_lo']:.3f}, "
                        f"{ci_cpu_ratio['ci_hi']:.3f}]"
                    )

        if accept_wins:
            verdict = "ACCEPT"
            reasons = accept_wins
        elif is_final_batch:
            verdict = "REJECT_NEUTRAL"
            reasons = ["no clear net win above bootstrap noise (do not merge free LOC)"]
        else:
            verdict = "CONTINUE"
            reasons = ["no clear win yet; continuing to next batch"]
    else:
        if is_final_batch:
            verdict = "REJECT_NEUTRAL"
            reasons = ["batch too small to accept without confirmation"]
        else:
            verdict = "CONTINUE"
            reasons = ["passed early-rejection screen; proceeding to confirmation batch"]

    return {
        "n_requested": len(instances),
        "n_paired": paired_models,
        "n_order_pairs": paired_order_rows,
        "orders": list(orders),
        "per_order": per_order,
        "verdict": verdict,
        "reasons": reasons,
        "primary_metric": primary_metric,
        "num_looks": looks,
        "confidence": conf,
        "collapse_untouched": collapse_untouched,
        "candidate_failures": cand_failures,
        "baseline_failures": base_failures,
        "baseline_solved": int(round(base_solved_sum)),
        "candidate_solved": int(round(cand_solved_sum)),
        "delta_solved": delta_solved,
        "delta_solved_mean": delta_solved_mean,
        "baseline_feasible": int(round(base_feas_sum)),
        "candidate_feasible": int(round(cand_feas_sum)),
        "delta_feasible": delta_feasible,
        "delta_feasible_mean": delta_feasible_mean,
        "ci_pdi": ci_pdi,
        "ci_gap_pp": ci_gap,
        "ci_sgm_ratio": ci_sgm_ratio,
        "ci_feasible": ci_feas,
        "ci_solved": ci_solved,
        "ci_presolve_s": ci_pre,
        "presolve_base_s": pre_base_sum,
        "presolve_cand_s": pre_cand_sum,
        "presolve_ratio": presolve_ratio,
        "sgm_time_base_s": sgm_base,
        "sgm_time_cand_s": sgm_cand,
        "sgm_time_ratio": sgm_ratio,
        "n_untouched": n_untouched,
        "n_changed": n_changed,
        "divergence_counts": divergence_counts,
        "sgm_ratio_changed": sgm_ratio_changed,
        "untouched_cpu_ratio": untouched_cpu_ratio,
        "ci_untouched_cpu_ratio": ci_untouched_cpu_ratio,
        "ci_cpu_ratio": ci_cpu_ratio,
        "untouched_profiler_deltas": untouched_profiler_deltas,
        "top_regressed_components": top_regressed_components,
        "top_improved_components": top_improved_components,
        "unsolved_bounds": unsolved_bounds,
    }


def replay_sequential_permuted_batches(
    baseline_map: dict[tuple[str, int], bench.RunResult],
    candidate_map: dict[tuple[str, int], bench.RunResult],
    order: list[str],
    orders: list[int],
    *,
    batch_sizes: tuple[int, ...] = (24, 48, 96, 240),
    time_limit: float = 10.0,
    n_boot: int = 2000,
    boot_seed: int = 2026,
    primary_metric: str = "pdi",
    collapse_untouched: bool = False,
) -> dict:
    """Replays Stage 2 sequential decision funnel across multi-order CSVs."""
    effective_batches = [b for b in batch_sizes if b <= len(order)]
    if not effective_batches or effective_batches[-1] < len(order):
        if len(order) not in effective_batches:
            effective_batches.append(len(order))

    num_looks = max(1, len(effective_batches))
    batch_reports: list[dict] = []
    decision_batch: int | None = None
    final_verdict: str | None = None
    final_reasons: list[str] = []

    for idx, bsize in enumerate(effective_batches):
        is_final = idx == len(effective_batches) - 1
        allow_accept = (idx >= 1) or (len(effective_batches) == 1)
        rep = evaluate_stage2_permuted_batch(
            baseline_map,
            candidate_map,
            order[:bsize],
            orders,
            time_limit=time_limit,
            is_final_batch=is_final,
            allow_accept=allow_accept,
            n_boot=n_boot,
            boot_seed=boot_seed,
            primary_metric=primary_metric,
            num_looks=num_looks,
            collapse_untouched=collapse_untouched,
        )
        rep["batch_index"] = idx + 1
        rep["batch_size"] = bsize
        batch_reports.append(rep)

        if decision_batch is None and rep["verdict"] in ("EARLY_REJECT", "ACCEPT", "REJECT_NEUTRAL"):
            decision_batch = bsize
            final_verdict = rep["verdict"]
            final_reasons = list(rep["reasons"])

    if final_verdict is None and batch_reports:
        decision_batch = batch_reports[-1]["batch_size"]
        final_verdict = batch_reports[-1]["verdict"]
        final_reasons = list(batch_reports[-1]["reasons"])

    return {
        "decision_batch": decision_batch,
        "verdict": final_verdict,
        "reasons": final_reasons,
        "primary_metric": primary_metric,
        "orders": list(orders),
        "num_looks": num_looks,
        "collapse_untouched": collapse_untouched,
        "batches": batch_reports,
    }


# =============================================================================
# 3. Solver Execution Helpers
# =============================================================================


def _opt_from_dicts(*pairs: tuple[dict, str]):
    for src, key in pairs:
        if isinstance(src, dict) and src.get(key) is not None:
            return src.get(key)
    return None


def _resolve_solchecker_bin() -> Path | None:
    if bench.SOLCHECKER_BIN.exists():
        return bench.SOLCHECKER_BIN
    common_root = _git_common_repo_root()
    if common_root is not None:
        cand = common_root / "benchmarks" / "tools" / "bin" / "solchecker"
        if cand.exists():
            return cand
    return None


def _verify_solution_with_fallback(
    mps: Path, sol_path: Path, solver_bin: Path
) -> tuple[bool, bool | None, list[str]]:
    sc = _resolve_solchecker_bin()
    if sc is not None and not bench.SOLCHECKER_BIN.exists():
        old = bench.SOLCHECKER_BIN
        try:
            bench.SOLCHECKER_BIN = sc
            return bench.verify_solution_files(mps, sol_path, solver_bin=solver_bin)
        finally:
            bench.SOLCHECKER_BIN = old
    return bench.verify_solution_files(mps, sol_path, solver_bin=solver_bin)


def run_solver_eval(
    mps: Path,
    solver_bin: Path,
    *,
    time_limit: float,
    seed: int,
    solu_map: dict[str, bench.SoluEntry],
    disable: str | None = None,
    deterministic: bool = False,
    node_limit: int | None = None,
    lp_iteration_limit: int | None = None,
    work_limit: int | None = None,
    watchdog_s: float | None = None,
    verify_mps: Path | None = None,
    instance_override: str | None = None,
    artifacts_dir: Path | None = None,
    artifact_name: str | None = None,
) -> bench.RunResult:
    """Runs `solver solve` on one MPS file and verifies its output via `solver check`,
    MIPLIB `solchecker`, and `.solu`."""
    mps = mps.resolve()
    verify_target = verify_mps.resolve() if verify_mps is not None else mps
    solver_bin = solver_bin.resolve()
    inst = instance_override if instance_override is not None else bench.instance_name(verify_target)
    if not solver_bin.exists():
        raise RuntimeError(f"Solver binary missing at {solver_bin}")

    with tempfile.TemporaryDirectory(prefix="gate_solve_") as td:
        wd = Path(td)
        res, sol_path = bench.run_rust_solver(
            mps,
            time_limit,
            seed,
            wd,
            solver_bin=solver_bin,
            disable=disable,
            deterministic=deterministic,
            node_limit=node_limit,
            lp_iteration_limit=lp_iteration_limit,
            work_limit=work_limit,
            watchdog_s=watchdog_s,
        )

        status = res["status"]
        primal = res["primal"]
        dual = res["dual"]
        sense = bench.normalize_obj_sense(res.get("sense") or bench.parse_mps_obj_sense(verify_target))

        errors: list[str] = []
        if res.get("error"):
            errors.append(str(res["error"]))
        check_ok = True
        solchecker_ok: bool | None = None
        has_sol = sol_path is not None and sol_path.exists() and sol_path.stat().st_size > 0
        if has_sol and sol_path is not None:
            check_ok, solchecker_ok, v_errs = _verify_solution_with_fallback(
                verify_target, sol_path, solver_bin
            )
            errors.extend(v_errs)

        solu_ok, s_errs = bench.check_solu_consistency(
            status, primal, dual, solu_map.get(inst), has_sol=has_sol, sense=sense
        )
        errors.extend(s_errs)
        if not solu_ok and status in ("ERROR", "UNKNOWN", "TIMEOUT", "KILLED", "INTERRUPTED"):
            check_ok = False

        verification_failed = (not check_ok) or (solchecker_ok is False) or (not solu_ok)
        raw_json_path, raw_trace_path = bench.persist_raw_artifacts(
            artifacts_dir,
            bench.RUST_SOLVER_NAME,
            artifact_name or bench.artifact_stem(inst),
            json_path=wd / "solver.json",
            trace_path=wd / "solver.trace.jsonl",
            sol_path=sol_path,
            keep_sol=verification_failed,
        )

        gap_pct: float | None = None
        if primal is not None and dual is not None:
            denom = max(abs(primal), abs(dual), 1e-10)
            gap_pct = abs(primal - dual) / denom * 100.0
        elif status in ("OPTIMAL", "INFEASIBLE") and check_ok and solu_ok:
            gap_pct = 0.0

        return bench.RunResult(
            instance=inst,
            solver=bench.RUST_SOLVER_NAME,
            status=status,
            primal=primal,
            dual=dual,
            gap_pct=gap_pct,
            nodes=res.get("nodes"),
            wall_time_s=float(res["wall_time_s"]),
            check_ok=check_ok,
            solchecker_ok=solchecker_ok,
            solu_ok=solu_ok,
            errors=errors,
            internal_time_s=res.get("internal_time_s"),
            lp_iters=res.get("lp_iters"),
            cuts_applied=res.get("cuts_applied"),
            parse_s=res.get("parse_s"),
            presolve_s=res.get("presolve_s"),
            root_lp_s=res.get("root_lp_s"),
            cuts_s=res.get("cuts_s"),
            heuristics_s=res.get("heuristics_s"),
            search_s=res.get("search_s"),
            primal_dual_integral=res.get("primal_dual_integral"),
            root_lp_bound=res.get("root_lp_bound"),
            orig_rows=res.get("orig_rows"),
            orig_cols=res.get("orig_cols"),
            orig_nnz=res.get("orig_nnz"),
            presolved_rows=res.get("presolved_rows"),
            presolved_cols=res.get("presolved_cols"),
            presolved_nnz=res.get("presolved_nnz"),
            root_bound_after_cuts=res.get("root_bound_after_cuts"),
            time_to_first_feasible_s=res.get("time_to_first_feasible_s"),
            lp_refactorizations=res.get("lp_refactorizations"),
            strong_branch_time_s=res.get("strong_branch_time_s"),
            work_units=res.get("work_units"),
            cpu_time_s=res.get("cpu_time_s"),
            peak_rss_mb=res.get("peak_rss_mb"),
            exit_code=res.get("exit_code"),
            signal_name=res.get("signal_name"),
            cpu_starved=bool(res.get("cpu_starved", False)),
            sense=sense,
            raw_json_path=raw_json_path,
            raw_trace_path=raw_trace_path,
        )


def _median_repeat_result(runs: list[bench.RunResult]) -> bench.RunResult:
    if len(runs) == 1:
        return runs[0]
    for r in runs:
        if _is_failed(r):
            return r
    ranked = sorted(runs, key=_audit_time_s)
    rep = ranked[len(ranked) // 2]
    cpu_vals = [float(r.cpu_time_s) for r in runs if r.cpu_time_s is not None and math.isfinite(r.cpu_time_s)]
    wall_vals = [float(r.wall_time_s) for r in runs if math.isfinite(r.wall_time_s)]
    med_cpu = statistics.median(cpu_vals) if cpu_vals else rep.cpu_time_s
    med_wall = statistics.median(wall_vals) if wall_vals else rep.wall_time_s
    return replace(
        rep,
        cpu_time_s=med_cpu,
        wall_time_s=med_wall,
        cpu_starved=any(r.cpu_starved for r in runs),
    )


def _run_repeated_solver_eval(
    mps: Path,
    solver_bin: Path,
    *,
    repeats: int = 1,
    artifact_name: str | None = None,
    **kwargs,
) -> bench.RunResult:
    n_rep = max(1, int(repeats))
    if n_rep == 1:
        if artifact_name is not None:
            kwargs["artifact_name"] = artifact_name
        return run_solver_eval(mps, solver_bin, **kwargs)
    base_stem = artifact_name or bench.artifact_stem(
        kwargs.get("instance_override") or bench.instance_name(kwargs.get("verify_mps") or mps)
    )
    runs: list[bench.RunResult] = []
    for rep_idx in range(n_rep):
        call_kw = dict(kwargs)
        call_kw["artifact_name"] = bench.artifact_stem(base_stem, repeat_idx=rep_idx)
        runs.append(run_solver_eval(mps, solver_bin, **call_kw))
    return _median_repeat_result(runs)


def run_permuted_solver_eval(
    orig_mps: Path,
    solver_bin: Path,
    *,
    order_id: int = 0,
    time_limit: float,
    seed: int,
    solu_map: dict[str, bench.SoluEntry],
    disable: str | None = None,
    deterministic: bool = False,
    node_limit: int | None = None,
    lp_iteration_limit: int | None = None,
    work_limit: int | None = None,
    watchdog_s: float | None = None,
    artifacts_dir: Path | None = None,
    artifact_name: str | None = None,
    repeats: int = 1,
) -> tuple[bench.RunResult, str]:
    """Solves a deterministic row/column permutation of `orig_mps` and verifies against `orig_mps`."""
    orig_mps = orig_mps.resolve()
    inst = bench.instance_name(orig_mps)
    stem = artifact_name or bench.artifact_stem(inst, order_id=order_id)
    with tempfile.TemporaryDirectory(prefix="gate_perm_") as td:
        input_mps, _orig_sha, input_sha = mps_permute.materialize_permuted_mps(
            orig_mps, order_id, Path(td)
        )
        res = _run_repeated_solver_eval(
            input_mps,
            solver_bin,
            repeats=repeats,
            time_limit=time_limit,
            seed=seed,
            solu_map=solu_map,
            disable=disable,
            deterministic=deterministic,
            node_limit=node_limit,
            lp_iteration_limit=lp_iteration_limit,
            work_limit=work_limit,
            watchdog_s=watchdog_s,
            verify_mps=orig_mps,
            instance_override=inst,
            artifacts_dir=artifacts_dir,
            artifact_name=stem,
        )
        return res, input_sha


def _write_dict_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        f.flush()
    tmp.replace(path)


def _baseline_sha256_from_csv(path: Path | None) -> str | None:
    if path is None:
        return None
    mp = bench.meta_path_for_csv(resolve_input_path(path))
    if not mp.exists():
        return None
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        val = data.get("binary_sha256")
        return val if isinstance(val, str) else None
    except Exception:
        return None


def _guard_resume_csv(csv_path: Path, expected_meta: dict, *, force_resume: bool) -> bool:
    mismatches = bench.check_resume_provenance(csv_path, expected_meta)
    if not mismatches:
        return True
    detail = "; ".join(mismatches)
    if force_resume:
        print(
            f"warning: forcing resume of {csv_path} despite provenance mismatch ({detail})",
            file=sys.stderr,
        )
        return True
    print(
        f"error: refusing to resume {csv_path} due to provenance mismatch ({detail}). "
        "Pass `--force-resume` to override.",
        file=sys.stderr,
    )
    return False


def _append_gate_ledger(
    *,
    timestamp: str,
    stage: str,
    verdict: str,
    exit_code: int,
    candidate_bin: Path,
    baseline_path: Path | None,
    baseline_sha256: str | None,
    limits: dict,
    jobs: int,
    disable: str | None,
    out_path: Path,
    run_id: str | None = None,
    raw_artifacts_dir: Path | None = None,
    threads: int = 1,
    cpu_starved_runs: int | None = None,
    extra: dict | None = None,
) -> None:
    git_commit, git_dirty = bench.git_provenance()
    entry: dict = {
        "timestamp": timestamp,
        "run_id": run_id or out_path.stem,
        "raw_artifacts_dir": (
            bench._display_path(raw_artifacts_dir) if raw_artifacts_dir is not None else None
        ),
        "tool": "gate",
        "stage": stage,
        "verdict": verdict,
        "exit_code": exit_code,
        "baseline_path": bench._display_path(baseline_path) if baseline_path is not None else None,
        "baseline_sha256": baseline_sha256,
        "candidate_path": bench._display_path(candidate_bin),
        "candidate_sha256": bench.file_sha256(candidate_bin),
        "binary_sha256": bench.file_sha256(candidate_bin),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "limits": limits,
        "threads": threads,
        "jobs": jobs,
        "disable": bench.normalize_disable(disable),
        "solchecker_enabled": _resolve_solchecker_bin() is not None,
        "cpu_starved_runs": cpu_starved_runs,
        "csv": bench._display_path(out_path),
    }
    entry.update(bench.machine_provenance())
    if extra:
        entry.update(extra)
    ledger_path = bench.BENCH_DIR / "results" / "experiments.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(entry) + "\n")


# =============================================================================
# 4. Stage 0 Subcommand (`presolve`, `root`, `lp56`)
# =============================================================================


def _run_stage0_presolve_one(
    mps: Path,
    solver_bin: Path,
    time_limit: float,
    seed: int,
    disable: str | None,
    solu_map: dict[str, bench.SoluEntry],
    artifacts_dir: Path | None = None,
) -> dict:
    inst = bench.instance_name(mps)
    with tempfile.TemporaryDirectory(prefix="gate_pre_") as td:
        wd = Path(td)
        json_path = wd / "pre.json"
        cmd = [
            str(solver_bin),
            "solve",
            str(mps),
            "--presolve-only",
            "--time-limit",
            str(time_limit),
            "--threads",
            "1",
            "--seed",
            str(seed),
            "--json-out",
            str(json_path),
            "--quiet",
        ]
        if disable:
            cmd.extend(["--disable", disable])

        wdog = max(time_limit + 7.0, 12.0)
        proc = bench.run_subprocess_measured(cmd, cwd=wd, timeout_s=wdog)
        elapsed = proc.wall_time_s
        starved = bench.is_cpu_starved(elapsed, proc.cpu_time_s, threads=1)
        if proc.timed_out:
            return {
                "instance": inst,
                "status": "TIMEOUT",
                "wall_time_s": elapsed,
                "presolve_s": elapsed,
                "orig_rows": None,
                "orig_cols": None,
                "orig_nnz": None,
                "presolved_rows": None,
                "presolved_cols": None,
                "presolved_nnz": None,
                "watchdog_timeout": True,
                "cpu_starved": starved,
                "solu_ok": False,
                "failed": True,
                "errors": f"watchdog timeout (>{wdog:.1f}s)",
            }

        data: dict | None = None
        json_err: str | None = None
        if json_path.exists():
            try:
                raw_txt = json_path.read_text(encoding="utf-8")
                parsed_obj = json.loads(raw_txt) if raw_txt.strip() else None
                if isinstance(parsed_obj, dict):
                    data = parsed_obj
                else:
                    json_err = "empty or invalid pre.json"
            except (OSError, json.JSONDecodeError) as exc:
                json_err = f"corrupt pre.json: {exc}"

        bench.persist_raw_artifacts(
            artifacts_dir,
            bench.RUST_SOLVER_NAME,
            bench.artifact_stem(inst),
            json_path=json_path,
        )

        if data is None or proc.returncode not in (0, 2, 3):
            sig_note = f" ({proc.signal_name})" if proc.signal_name else ""
            detail = f"exit={proc.returncode}{sig_note}"
            if json_err:
                detail += f" {json_err}"
            if proc.stderr.strip():
                detail += f" {proc.stderr.strip()[:250]}"
            return {
                "instance": inst,
                "status": "KILLED" if (proc.returncode is not None and proc.returncode < 0) else "ERROR",
                "wall_time_s": elapsed,
                "presolve_s": None,
                "orig_rows": None,
                "orig_cols": None,
                "orig_nnz": None,
                "presolved_rows": None,
                "presolved_cols": None,
                "presolved_nnz": None,
                "watchdog_timeout": elapsed > 12.0,
                "cpu_starved": starved,
                "solu_ok": False,
                "failed": True,
                "errors": detail,
            }

        phases = data.get("phases") or {}
        tel = data.get("telemetry") or {}
        mat = tel.get("matrix") or {}

        status = data.get("status", "UNKNOWN")
        primal = data.get("primal_bound")
        dual = data.get("dual_bound")
        sense = bench.normalize_obj_sense(data.get("sense") or bench.parse_mps_obj_sense(mps))
        solu_ok = True
        errs: list[str] = []
        if status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED", "INFEASIBLE_OR_UNBOUNDED"):
            solu_ok, s_errs = bench.check_solu_consistency(
                status, primal, dual, solu_map.get(inst), has_sol=(primal is not None), sense=sense
            )
            errs.extend(s_errs)
        elif status in ("ERROR", "UNKNOWN", "TIMEOUT", "KILLED", "INTERRUPTED"):
            solu_ok = False
            errs.append(f"invalid status '{status}'")

        wdog_hit = elapsed > 12.0
        if wdog_hit:
            errs.append(f"wall_time_s={elapsed:.2f}s > 12.0s")

        return {
            "instance": inst,
            "status": status,
            "wall_time_s": elapsed,
            "presolve_s": phases.get("presolve_s", elapsed),
            "orig_rows": _opt_from_dicts((mat, "orig_rows"), (tel, "orig_rows"), (data, "orig_rows")),
            "orig_cols": _opt_from_dicts((mat, "orig_cols"), (tel, "orig_cols"), (data, "orig_cols")),
            "orig_nnz": _opt_from_dicts((mat, "orig_nnz"), (tel, "orig_nnz"), (data, "orig_nnz")),
            "presolved_rows": _opt_from_dicts(
                (mat, "presolved_rows"), (tel, "presolved_rows"), (data, "presolved_rows")
            ),
            "presolved_cols": _opt_from_dicts(
                (mat, "presolved_cols"), (tel, "presolved_cols"), (data, "presolved_cols")
            ),
            "presolved_nnz": _opt_from_dicts(
                (mat, "presolved_nnz"), (tel, "presolved_nnz"), (data, "presolved_nnz")
            ),
            "watchdog_timeout": wdog_hit,
            "cpu_starved": starved,
            "solu_ok": solu_ok,
            "failed": (not solu_ok) or wdog_hit or bool(errs),
            "errors": "; ".join(errs),
        }


def run_stage0(args: argparse.Namespace) -> int:
    order_data = load_stratified_order(args.order_json)
    solver_bin = args.solver_bin
    if not solver_bin.exists():
        print(f"error: solver binary not found at {solver_bin}", file=sys.stderr)
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = (
        args.out
        if args.out is not None
        else bench.BENCH_DIR / "results" / "latest" / f"stage0_{args.mode}_{ts}.csv"
    )
    keep_raw = not bool(getattr(args, "no_raw_artifacts", False))
    run_id = out_path.stem
    raw_artifacts_dir = (out_path.parent / f"{run_id}_artifacts") if keep_raw else None
    solu_map = bench.parse_solu(bench.SOLU_FILE)

    if args.mode == "presolve":
        tl = args.time_limit if args.time_limit is not None else 5.0
        names = order_data["order_240"][: args.n] if args.n else list(order_data["order_240"])
        mps_map = resolve_mps_paths(names, jobs=args.jobs)
        mps_list = [mps_map[n] for n in names if n in mps_map]
        print(
            f"[Stage 0: presolve] n={len(mps_list)} | tl={tl}s | jobs={args.jobs} | "
            f"bin={solver_bin} | disable={args.disable or 'none'}"
        )
        rows: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [
                pool.submit(
                    _run_stage0_presolve_one,
                    mps,
                    solver_bin,
                    tl,
                    args.seed,
                    args.disable,
                    solu_map,
                    raw_artifacts_dir,
                )
                for mps in mps_list
            ]
            for fut in concurrent.futures.as_completed(futs):
                rows.append(fut.result())
        order_idx = {n: i for i, n in enumerate(names)}
        rows.sort(key=lambda r: order_idx.get(r["instance"], 10**9))
        _write_dict_csv_atomic(out_path, STAGE0_PRESOLVE_FIELDS, rows)
        bench.write_run_metadata_atomic(
            out_path,
            bench.build_run_metadata(
                solver_bin=solver_bin,
                time_limit_s=tl,
                seed=args.seed,
                jobs=args.jobs,
                threads=1,
                run_id=run_id,
                raw_artifacts_dir=raw_artifacts_dir,
                cpu_starved_runs=sum(1 for r in rows if r.get("cpu_starved")),
                node_limit=0,
                lp_iteration_limit=None,
                disable=args.disable,
                deterministic=False,
                baseline=bench._display_path(args.baseline_csv) if args.baseline_csv is not None else None,
                extra={"tool": "gate", "stage": "stage0_presolve"},
            ),
        )

        timeouts = sum(1 for r in rows if r["watchdog_timeout"])
        failures = sum(1 for r in rows if r["failed"])
        total_pre = sum(float(r["presolve_s"] or 0.0) for r in rows)
        med_pre = statistics.median([float(r["presolve_s"] or 0.0) for r in rows]) if rows else 0.0
        print(
            f"  Presolve summary: n={len(rows)} | total_presolve={total_pre:.2f}s | "
            f"median={med_pre:.3f}s | timeouts={timeouts} | failures={failures}"
        )

        reasons: list[str] = []
        if timeouts > 0:
            reasons.append(f"watchdog_timeouts={timeouts}")
        if failures > 0:
            reasons.append(f"failures={failures}")

        if args.baseline_csv is not None:
            b_resolved = resolve_input_path(args.baseline_csv)
            base_pre_by_inst: dict[str, float] = {}
            with b_resolved.open("r", newline="", encoding="utf-8") as f:
                for brow in csv.DictReader(f):
                    if brow.get("solver") and not bench.is_rust_solver_name(brow["solver"]):
                        continue
                    v = bench._parse_opt_float(brow.get("presolve_s"))
                    if v is not None:
                        base_pre_by_inst[brow["instance"]] = v
            paired_b = 0.0
            paired_c = 0.0
            paired_n = 0
            for r in rows:
                inst = r["instance"]
                if inst in base_pre_by_inst and r["presolve_s"] is not None:
                    paired_b += max(0.0, base_pre_by_inst[inst])
                    paired_c += max(0.0, float(r["presolve_s"]))
                    paired_n += 1
            ratio = (paired_c / paired_b) if paired_b > 1e-6 else 1.0
            print(
                f"  Paired vs baseline (n={paired_n}): {paired_b:.2f}s -> {paired_c:.2f}s "
                f"({ratio:.3f}x, {(ratio - 1.0) * 100.0:+.1f}%)"
            )
            if ratio > 1.15:
                reasons.append(f"presolve slowdown {ratio:.3f}x (> 1.15x)")

        verdict = "REJECT" if reasons else "PASS"
        print(f"Stage 0 [presolve] VERDICT: {verdict}" + (f" ({'; '.join(reasons)})" if reasons else ""))
        print(f"Saved -> {out_path}")
        return 1 if verdict == "REJECT" else 0

    if args.mode == "root":
        tl = args.time_limit if args.time_limit is not None else 3.0
        names = order_data["order_240"][: args.n] if args.n else list(order_data["order_240"])
        mps_map = resolve_mps_paths(names, jobs=args.jobs)
        mps_list = [mps_map[n] for n in names if n in mps_map]
        print(
            f"[Stage 0: root] n={len(mps_list)} | node_limit=1 | tl={tl}s | jobs={args.jobs} | "
            f"bin={solver_bin} | disable={args.disable or 'none'}"
        )
        results: list[bench.RunResult] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [
                pool.submit(
                    run_solver_eval,
                    mps,
                    solver_bin,
                    time_limit=tl,
                    seed=args.seed,
                    solu_map=solu_map,
                    disable=args.disable,
                    node_limit=1,
                    watchdog_s=max(tl + 15.0, 20.0),
                    artifacts_dir=raw_artifacts_dir,
                )
                for mps in mps_list
            ]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())
        order_idx = {n: i for i, n in enumerate(names)}
        results.sort(key=lambda r: order_idx.get(r.instance, 10**9))

        rows = [
            {
                "instance": r.instance,
                "status": r.status,
                "sense": r.sense or "min",
                "primal": r.primal,
                "dual": r.dual,
                "root_bound_before_cuts": r.root_lp_bound,
                "root_bound_after_cuts": r.root_bound_after_cuts,
                "cuts_s": r.cuts_s,
                "cuts_applied": r.cuts_applied,
                "lp_iters": r.lp_iters,
                "presolve_s": r.presolve_s,
                "root_lp_s": r.root_lp_s,
                "wall_time_s": r.wall_time_s,
                "check_ok": r.check_ok,
                "solchecker_ok": r.solchecker_ok,
                "solu_ok": r.solu_ok,
                "failed": _is_failed(r),
                "errors": "; ".join(r.errors),
            }
            for r in results
        ]
        _write_dict_csv_atomic(out_path, STAGE0_ROOT_FIELDS, rows)
        bench.write_run_metadata_atomic(
            out_path,
            bench.build_run_metadata(
                solver_bin=solver_bin,
                time_limit_s=tl,
                seed=args.seed,
                jobs=args.jobs,
                threads=1,
                run_id=run_id,
                raw_artifacts_dir=raw_artifacts_dir,
                cpu_starved_runs=sum(1 for r in results if r.cpu_starved),
                node_limit=1,
                lp_iteration_limit=None,
                disable=args.disable,
                deterministic=False,
                baseline=bench._display_path(args.baseline_csv) if args.baseline_csv is not None else None,
                extra={"tool": "gate", "stage": "stage0_root"},
            ),
        )

        failures = sum(1 for r in results if _is_failed(r))
        total_wall = sum(r.wall_time_s for r in results)
        total_cuts_s = sum(float(r.cuts_s or 0.0) for r in results)
        total_cuts_app = sum(int(r.cuts_applied or 0) for r in results)
        print(
            f"  Root summary: n={len(results)} | wall={total_wall:.2f}s | cuts_s={total_cuts_s:.2f}s | "
            f"cuts_applied={total_cuts_app} | failures={failures}"
        )

        reasons = []
        if failures > 0:
            reasons.append(f"failures={failures}")

        if args.baseline_csv is not None:
            base_rows = _load_root_csv(args.baseline_csv)
            tightened = 0
            loosened = 0
            closure_deltas: list[float] = []
            b_wall_sum = 0.0
            c_wall_sum = 0.0
            for r in results:
                b = base_rows.get(r.instance)
                if b is None:
                    continue
                b_wall_sum += float(b["wall_time_s"] or 0.0)
                c_wall_sum += r.wall_time_s
                b_after = b.get("root_bound_after_cuts")
                c_after = r.root_bound_after_cuts
                if b_after is not None and c_after is not None:
                    scale = max(1.0, abs(b_after), abs(c_after))
                    sense = bench.normalize_obj_sense(r.sense or b.get("sense"))
                    if sense == "max":
                        if c_after < b_after - 1e-5 * scale:
                            tightened += 1
                        elif c_after > b_after + 1e-5 * scale:
                            loosened += 1
                    else:
                        if c_after > b_after + 1e-5 * scale:
                            tightened += 1
                        elif c_after < b_after - 1e-5 * scale:
                            loosened += 1
                    entry = solu_map.get(r.instance)
                    b_before = b.get("root_bound_before_cuts")
                    if entry is not None and entry.value is not None and b_before is not None:
                        if sense == "max" and b_before > entry.value + 1e-6:
                            denom = b_before - entry.value
                            b_cl = max(0.0, min(1.0, (b_before - b_after) / denom))
                            c_cl = max(0.0, min(1.0, (b_before - c_after) / denom))
                            closure_deltas.append((c_cl - b_cl) * 100.0)
                        elif sense != "max" and entry.value > b_before + 1e-6:
                            denom = entry.value - b_before
                            b_cl = max(0.0, min(1.0, (b_after - b_before) / denom))
                            c_cl = max(0.0, min(1.0, (c_after - b_before) / denom))
                            closure_deltas.append((c_cl - b_cl) * 100.0)
            w_ratio = (c_wall_sum / b_wall_sum) if b_wall_sum > 1e-6 else 1.0
            mean_cl = (sum(closure_deltas) / len(closure_deltas)) if closure_deltas else 0.0
            print(
                f"  Paired root vs baseline: tightened={tightened} loosened={loosened} | "
                f"mean_gap_closed_delta={mean_cl:+.2f}pp (n={len(closure_deltas)}) | "
                f"wall_ratio={w_ratio:.3f}x"
            )
            if w_ratio > 1.25 and tightened <= loosened:
                reasons.append(f"root runtime regressed {w_ratio:.3f}x without net bound tightening")

        verdict = "REJECT" if reasons else "PASS"
        print(f"Stage 0 [root] VERDICT: {verdict}" + (f" ({'; '.join(reasons)})" if reasons else ""))
        print(f"Saved -> {out_path}")
        return 1 if verdict == "REJECT" else 0

    if args.mode == "lp56":
        tl = args.time_limit if args.time_limit is not None else 10.0
        names = order_data["lp_stuck_56"][: args.n] if args.n else list(order_data["lp_stuck_56"])
        mps_map = resolve_mps_paths(names, jobs=args.jobs)
        mps_list = [mps_map[n] for n in names if n in mps_map]
        print(
            f"[Stage 0: lp56] n={len(mps_list)} | tl={tl}s | jobs={args.jobs} | bin={solver_bin}"
        )

        def _eval_lp_one(mps: Path) -> dict:
            inst = bench.instance_name(mps)
            with tempfile.TemporaryDirectory(prefix="gate_lp56_") as td:
                rel_path = bench_lp.relax_mps_to_lp(mps, Path(td) / f"{inst}.mps")
                s_res = bench_lp.run_solver_lp(
                    rel_path, solver_bin=solver_bin, time_limit=tl, seed=args.seed
                )
                h_res = (
                    bench_lp.run_highs_lp(
                        rel_path, time_limit=tl, seed=args.seed, highs_presolve="off"
                    )
                    if bench.highs_available()
                    else {"status": "SKIP", "obj": None, "iters": None, "time_s": None}
                )
            s_ips = (
                round(s_res["iters"] / max(s_res["time_s"], 1e-6), 1)
                if s_res["iters"] and s_res["time_s"]
                else None
            )
            h_ips = (
                round(h_res["iters"] / max(h_res["time_s"], 1e-6), 1)
                if h_res["iters"] and h_res["time_s"]
                else None
            )
            agree, _, rel_diff = bench_lp.check_lp_objective_agreement(s_res["obj"], h_res["obj"])
            t_ratio = (
                round(s_res["time_s"] / max(h_res["time_s"], 1e-6), 3)
                if s_res["time_s"] is not None and h_res["time_s"] is not None
                else None
            )
            return {
                "instance": inst,
                "solver_status": s_res["status"],
                "solver_obj": s_res["obj"],
                "solver_iters": s_res["iters"],
                "solver_time_s": s_res["time_s"],
                "solver_iters_per_s": s_ips,
                "highs_status": h_res["status"],
                "highs_obj": h_res["obj"],
                "highs_iters": h_res["iters"],
                "highs_time_s": h_res["time_s"],
                "highs_iters_per_s": h_ips,
                "obj_agree": agree,
                "obj_rel_diff": rel_diff,
                "time_ratio_s_over_h": t_ratio,
            }

        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(_eval_lp_one, mps) for mps in mps_list]
            for fut in concurrent.futures.as_completed(futs):
                rows.append(fut.result())
        order_idx = {n: i for i, n in enumerate(names)}
        rows.sort(key=lambda r: order_idx.get(r["instance"], 10**9))
        _write_dict_csv_atomic(out_path, STAGE0_LP56_FIELDS, rows)
        bench.write_run_metadata_atomic(
            out_path,
            bench.build_run_metadata(
                solver_bin=solver_bin,
                time_limit_s=tl,
                seed=args.seed,
                jobs=args.jobs,
                node_limit=None,
                lp_iteration_limit=None,
                disable=args.disable,
                deterministic=False,
                baseline=bench._display_path(args.baseline_csv) if args.baseline_csv is not None else None,
                extra={"tool": "gate", "stage": "stage0_lp56"},
            ),
        )

        s_solved = sum(1 for r in rows if r["solver_status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED"))
        h_solved = sum(1 for r in rows if r["highs_status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED"))
        s_times = [
            min(float(r["solver_time_s"]), tl)
            if r["solver_status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") and r["solver_time_s"] is not None
            else tl
            for r in rows
        ]
        h_times = [
            min(float(r["highs_time_s"]), tl)
            if r["highs_status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") and r["highs_time_s"] is not None
            else tl
            for r in rows
        ]
        s_sgm = bench.shifted_geom_mean(s_times, shift=1.0)
        h_sgm = bench.shifted_geom_mean(h_times, shift=1.0)
        agreed = sum(1 for r in rows if r["obj_agree"] is True)
        disagreed = sum(1 for r in rows if r["obj_agree"] is False)
        print(
            f"  LP-56 summary (n={len(rows)}): solver solved={s_solved}/{len(rows)} (SGM={s_sgm:.3f}s) | "
            f"highs solved={h_solved}/{len(rows)} (SGM={h_sgm:.3f}s) | "
            f"obj_agree={agreed}, obj_disagree={disagreed}"
        )
        verdict = "REJECT" if disagreed > 0 else "PASS"
        print(f"Stage 0 [lp56] VERDICT: {verdict}")
        print(f"Saved -> {out_path}")
        return 1 if verdict == "REJECT" else 0

    raise ValueError(f"Unsupported stage0 mode: {args.mode}")


def _load_root_csv(path: Path) -> dict[str, dict]:
    resolved = resolve_input_path(path)
    out: dict[str, dict] = {}
    with resolved.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("solver") and not bench.is_rust_solver_name(row["solver"]):
                continue
            inst = (row.get("instance") or "").strip()
            if not inst:
                continue
            out[inst] = {
                "sense": (row.get("sense") or "").strip().lower() or None,
                "wall_time_s": bench._parse_opt_float(row.get("wall_time_s")),
                "root_bound_before_cuts": bench._parse_opt_float(
                    row.get("root_bound_before_cuts") or row.get("root_lp_bound")
                ),
                "root_bound_after_cuts": bench._parse_opt_float(row.get("root_bound_after_cuts")),
                "cuts_s": bench._parse_opt_float(row.get("cuts_s")),
            }
    return out


# =============================================================================
# 5. Stage 1 Subcommand (Deterministic Fixed-Work Gate)
# =============================================================================


def run_stage1_instances(
    names: list[str],
    solver_bin: Path,
    *,
    time_limit: float = 3.0,
    lp_iteration_limit: int = STAGE1_DEFAULT_LP_ITERATION_LIMIT,
    work_limit: int | None = None,
    seed: int = 42,
    jobs: int = 4,
    disable: str | None = None,
    artifacts_dir: Path | None = None,
) -> list[bench.RunResult]:
    """Runs deterministic fixed-work Stage 1 evaluation on a list of Tier 2 instances."""
    solu_map = bench.parse_solu(bench.SOLU_FILE)
    mps_map = resolve_mps_paths(names, jobs=jobs)
    mps_list = [mps_map[n] for n in names if n in mps_map]
    results: list[bench.RunResult] = []
    wdog = max(time_limit * 20.0, 60.0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [
            pool.submit(
                run_solver_eval,
                mps,
                solver_bin,
                time_limit=time_limit,
                seed=seed,
                solu_map=solu_map,
                disable=disable,
                deterministic=True,
                lp_iteration_limit=None if work_limit is not None else lp_iteration_limit,
                work_limit=work_limit,
                watchdog_s=wdog,
                artifacts_dir=artifacts_dir,
            )
            for mps in mps_list
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    order_idx = {n: i for i, n in enumerate(names)}
    results.sort(key=lambda r: order_idx.get(r.instance, 10**9))
    return results


def print_stage1_summary(report: dict) -> None:
    cg = (
        f"{report['common_gap_delta_pp']:+.2f}pp (n={report['common_gap_n']})"
        if report["common_gap_delta_pp"] is not None
        else "—"
    )
    mg = (
        f"{report['median_gap_delta_pp']:+.2f}pp"
        if report["median_gap_delta_pp"] is not None
        else "—"
    )
    print("\n### Stage 1 Deterministic Fixed-Work Gate Summary")
    print(f"- Paired instances : {report['paired_n']}")
    print(f"- Candidate fails  : {report['candidate_failures']} (baseline={report['baseline_failures']})")
    print(
        f"- Solved           : {report['baseline_solved']} -> {report['candidate_solved']} "
        f"({report['solved_delta']:+d})"
    )
    print(
        f"- Feasible/Proven  : {report['baseline_feasible']} -> {report['candidate_feasible']} "
        f"({report['feasible_delta']:+d})"
    )
    print(f"- Common Gap delta : mean={cg} | median={mg}")
    print(
        f"- Presolve time    : {report['presolve_base_s']:.2f}s -> {report['presolve_cand_s']:.2f}s "
        f"({report['presolve_ratio']:.3f}x)"
    )
    print(
        f"- Nodes SGM (100)  : {report['nodes_sgm_base']:.1f} -> {report['nodes_sgm_cand']:.1f} "
        f"({report['nodes_sgm_ratio']:.3f}x)"
    )
    print(
        f"- Gap >1pp swings  : improved={report['improved_count']} vs regressed={report['regressed_count']}"
    )
    if report.get("warnings"):
        print(f"- Warnings         : {'; '.join(report['warnings'])}")
    reason_txt = f" ({'; '.join(report['reasons'])})" if report["reasons"] else ""
    print(f"- VERDICT          : **{report['verdict']}**{reason_txt}")


def run_stage1(args: argparse.Namespace) -> int:
    order_data = load_stratified_order(args.order_json)
    lp_stuck = set(order_data.get("lp_stuck_56", []))
    non_lp_stuck = [x for x in order_data["order_240"] if x not in lp_stuck]
    names = (
        non_lp_stuck[: args.n]
        if args.n is not None
        else list(order_data["stage1_48"])
    )
    solver_bin = args.solver_bin
    if not solver_bin.exists():
        print(f"error: solver binary not found at {solver_bin}", file=sys.stderr)
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.out is not None:
        out_path = args.out
    elif args.save_baseline:
        out_path = DEFAULT_STAGE1_BASELINE_CSV
    else:
        out_path = bench.BENCH_DIR / "results" / "latest" / f"stage1_{ts}.csv"

    work_limit: int | None = getattr(args, "work_limit", None)
    eff_lp_iters = None if work_limit is not None else args.lp_iteration_limit
    keep_raw = not bool(getattr(args, "no_raw_artifacts", False))
    run_id = out_path.stem
    raw_artifacts_dir = (out_path.parent / f"{run_id}_artifacts") if keep_raw else None
    sc_status = "ON" if _resolve_solchecker_bin() is not None else "OFF"
    lim_str = (
        f"work_limit={work_limit}" if work_limit is not None else f"lp_iters={args.lp_iteration_limit}"
    )
    print(
        f"[Stage 1] n={len(names)} | det=ON | {lim_str} | "
        f"tl={args.time_limit}s | seed={args.seed} | jobs={args.jobs} | "
        f"solchecker={sc_status} | bin={solver_bin} | disable={args.disable or 'none'}"
    )

    results = run_stage1_instances(
        names,
        solver_bin,
        time_limit=args.time_limit,
        lp_iteration_limit=args.lp_iteration_limit,
        work_limit=work_limit,
        seed=args.seed,
        jobs=args.jobs,
        disable=args.disable,
        artifacts_dir=raw_artifacts_dir,
    )
    starved_runs = sum(1 for r in results if r.cpu_starved)
    bench.write_results_csv_atomic(out_path, results)
    bench.write_run_metadata_atomic(
        out_path,
        bench.build_run_metadata(
            solver_bin=solver_bin,
            time_limit_s=args.time_limit,
            seed=args.seed,
            jobs=args.jobs,
            threads=1,
            run_id=run_id,
            raw_artifacts_dir=raw_artifacts_dir,
            cpu_starved_runs=starved_runs,
            node_limit=None,
            lp_iteration_limit=eff_lp_iters,
            work_limit=work_limit,
            disable=args.disable,
            deterministic=True,
            baseline=bench._display_path(args.baseline_csv) if args.baseline_csv is not None else None,
            extra={"tool": "gate", "stage": "stage1"},
        ),
    )

    cand_map = {r.instance: r for r in results}
    fails = sum(1 for r in results if _is_failed(r))
    solved = sum(1 for r in results if _is_verified_solved(r))
    feas = sum(1 for r in results if _has_feasible_or_infeasible_proof(r))
    print(f"  Run complete: solved={solved}/{len(results)} | feasible={feas}/{len(results)} | fails={fails}")
    print(f"  Saved -> {out_path}")

    s1_limits = {
        "time_limit_s": args.time_limit,
        "node_limit": None,
        "lp_iteration_limit": args.lp_iteration_limit,
        "seed": args.seed,
        "deterministic": True,
        "n": len(names),
    }

    if args.save_baseline or args.baseline_csv is None:
        verdict = "REJECT" if fails > 0 else "PASS"
        rc = 1 if fails > 0 else 0
        _append_gate_ledger(
            timestamp=ts,
            stage="stage1",
            verdict=verdict,
            exit_code=rc,
            candidate_bin=solver_bin,
            baseline_path=None,
            baseline_sha256=None,
            limits=s1_limits,
            jobs=args.jobs,
            disable=args.disable,
            out_path=out_path,
            run_id=run_id,
            raw_artifacts_dir=raw_artifacts_dir,
            cpu_starved_runs=starved_runs,
            extra={"instances": len(results), "solved": solved, "feasible": feas, "failures": fails},
        )
        if fails > 0:
            print(f"Stage 1 VERDICT: REJECT (candidate_failures={fails})")
            return 1
        print("Stage 1 baseline saved cleanly.")
        return 0

    base_map = load_solver_results_csv(args.baseline_csv, solver_name=bench.RUST_SOLVER_NAME)
    report = evaluate_stage1_verdict(base_map, cand_map, instances=names)
    print_stage1_summary(report)
    rc = 0 if report["verdict"] == "PASS" else 1
    _append_gate_ledger(
        timestamp=ts,
        stage="stage1",
        verdict=report["verdict"],
        exit_code=rc,
        candidate_bin=solver_bin,
        baseline_path=args.baseline_csv,
        baseline_sha256=_baseline_sha256_from_csv(args.baseline_csv),
        limits=s1_limits,
        jobs=args.jobs,
        disable=args.disable,
        out_path=out_path,
        run_id=run_id,
        raw_artifacts_dir=raw_artifacts_dir,
        cpu_starved_runs=starved_runs,
        extra={
            "instances": len(results),
            "solved": solved,
            "feasible": feas,
            "failures": fails,
            "solved_delta": report["solved_delta"],
            "feasible_delta": report["feasible_delta"],
            "common_gap_delta_pp": report["common_gap_delta_pp"],
            "presolve_ratio": round(report["presolve_ratio"], 4),
            "warnings": report["warnings"],
        },
    )
    return rc


# =============================================================================
# 6. Stage 2 Subcommand & Offline `compare` Replay
# =============================================================================


def _fmt_ci(ci: dict, fmt: str = "+.4f", suffix: str = "") -> str:
    if ci["point"] is None:
        return "—"
    return f"{ci['point']:{fmt}}{suffix} [{ci['ci_lo']:{fmt}}, {ci['ci_hi']:{fmt}}]"


def print_stage2_batch_table(batches: list[dict]) -> None:
    conf_label = f"{batches[0].get('confidence', 0.95) * 100.0:g}%" if batches else "95%"
    print(
        f"\n| Batch | n | Fail | dSolved | dFeas | dPDI [{conf_label} CI] | dGap_pp [{conf_label} CI] | "
        f"Presolve | SGM Time [{conf_label} CI] | Decision |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :--- | :--- |")
    for b in batches:
        pdi_s = _fmt_ci(b["ci_pdi"], "+.4f")
        gap_s = _fmt_ci(b["ci_gap_pp"], "+.2f", "pp")
        pre_s = f"{b['presolve_ratio']:.3f}x"
        sgm_ci = b.get("ci_sgm_ratio")
        if sgm_ci and sgm_ci.get("point") is not None:
            sgm_s = (
                f"{b['sgm_time_cand_s']:.3f}s ({sgm_ci['point']:.3f}x "
                f"[{sgm_ci['ci_lo']:.3f}, {sgm_ci['ci_hi']:.3f}])"
            )
        else:
            sgm_s = f"{b['sgm_time_cand_s']:.3f}s ({b['sgm_time_ratio']:.3f}x)"
        print(
            f"| B{b['batch_index']} ({b['batch_size']}) | {b['n_paired']} | {b['candidate_failures']} | "
            f"{b['delta_solved']:+d} | {b['delta_feasible']:+d} | {pdi_s} | {gap_s} | "
            f"{pre_s} | {sgm_s} | **{b['verdict']}** |"
        )
    if batches:
        last = batches[-1]
        div = last.get("divergence_counts") or {}
        sgm_ch = last.get("sgm_ratio_changed")
        sgm_ch_s = f"{sgm_ch:.4f}x" if sgm_ch is not None else "—"
        print(
            f"\n- Primary metric: `{last.get('primary_metric', 'pdi')}` "
            f"(looks={last.get('num_looks', 1)}, CI={conf_label}, "
            f"collapse_untouched={'ON' if last.get('collapse_untouched') else 'OFF'})"
        )
        print(
            f"- Trace diff: untouched={last.get('n_untouched', 0)}, changed={last.get('n_changed', 0)} "
            f"(presolve={div.get('presolve', 0)}, root={div.get('root', 0)}, tree={div.get('tree', 0)}) | "
            f"sgm_ratio_changed={sgm_ch_s}"
        )
        u_ci = last.get("ci_untouched_cpu_ratio") or {}
        if u_ci.get("n", 0) and u_ci.get("point") is not None:
            reg_c = last.get("top_regressed_components") or []
            imp_c = last.get("top_improved_components") or []
            extra_parts: list[str] = []
            if int(u_ci["n"]) < _UNTOUCHED_SPEED_MIN_MODELS:
                extra_parts.append(f"underpowered n<{_UNTOUCHED_SPEED_MIN_MODELS}, not gated")
            if reg_c:
                extra_parts.append(f"top_regressed={'; '.join(reg_c)}")
            if imp_c:
                extra_parts.append(f"top_improved={'; '.join(imp_c)}")
            extra_s = f" | {' | '.join(extra_parts)}" if extra_parts else ""
            print(
                f"- Untouched speed audit (n={u_ci['n']}): "
                f"{u_ci['point']:.3f}x [{u_ci['ci_lo']:.3f}, {u_ci['ci_hi']:.3f}]{extra_s}"
            )
        ub = last.get("unsolved_bounds") or {}
        mg = ub.get("mean_gap_delta_pp")
        mg_s = f"{mg:+.2f}pp" if mg is not None else "—"
        print(
            f"- Unsolved bounds (common={ub.get('common_unsolved', 0)}): "
            f"primal +{ub.get('primal_better', 0)}/-{ub.get('primal_worse', 0)}, "
            f"dual +{ub.get('dual_better', 0)}/-{ub.get('dual_worse', 0)}, "
            f"mean_gap_delta={mg_s}"
        )
        per_order = last.get("per_order")
        orders = last.get("orders") or []
        if per_order and len(orders) > 1:
            print(
                f"\n### Per-Order Breakdown (models={last.get('n_paired', 0)}, "
                f"order_pairs={last.get('n_order_pairs', 0)}, orders={orders})"
            )
            print("| Order | Paired | Fail | dSolved | dFeas | Mean dPDI | Mean dGap_pp | SGM Ratio |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for oid in orders:
                row = per_order.get(oid) or per_order.get(str(oid)) or {}
                mp = row.get("mean_delta_pdi")
                mgp = row.get("mean_delta_gap_pp")
                mp_s = f"{mp:+.4f}" if mp is not None else "—"
                mgp_s = f"{mgp:+.2f}pp" if mgp is not None else "—"
                print(
                    f"| {oid} | {row.get('n_paired', 0)} | {row.get('candidate_failures', 0)} | "
                    f"{row.get('delta_solved', 0):+d} | {row.get('delta_feasible', 0):+d} | "
                    f"{mp_s} | {mgp_s} | {row.get('sgm_time_ratio', 1.0):.4f}x |"
                )


def run_interleaved_pair(
    pair_idx: int,
    mps: Path,
    base_bin: Path,
    cand_bin: Path,
    *,
    time_limit: float,
    seed: int,
    solu_map: dict[str, tuple[str, float | None]],
    disable: str | None = None,
    deterministic: bool = False,
    node_limit: int | None = None,
    lp_iteration_limit: int | None = None,
    work_limit: int | None = None,
    verify_mps: Path | None = None,
    instance_override: str | None = None,
    base_artifacts_dir: Path | None = None,
    cand_artifacts_dir: Path | None = None,
    artifact_name: str | None = None,
    repeats: int = 1,
) -> tuple[bench.RunResult, bench.RunResult]:
    """Runs baseline and candidate back-to-back in alternating order (B,C on even; C,B on odd)
    to cancel monotonic thermal drift and transient host CPU contention."""
    n_rep = max(1, int(repeats))
    b_runs: list[bench.RunResult] = []
    c_runs: list[bench.RunResult] = []
    base_stem = artifact_name or bench.artifact_stem(
        instance_override or bench.instance_name(verify_mps or mps)
    )
    for rep_idx in range(n_rep):
        rep_stem = (
            bench.artifact_stem(base_stem, repeat_idx=rep_idx)
            if n_rep > 1
            else artifact_name
        )
        base_kw: dict = {
            "time_limit": time_limit,
            "seed": seed,
            "solu_map": solu_map,
            "disable": None,
            "deterministic": deterministic,
            "node_limit": node_limit,
            "lp_iteration_limit": lp_iteration_limit,
            "work_limit": work_limit,
            "verify_mps": verify_mps,
            "instance_override": instance_override,
        }
        cand_kw: dict = {
            "time_limit": time_limit,
            "seed": seed,
            "solu_map": solu_map,
            "disable": disable,
            "deterministic": deterministic,
            "node_limit": node_limit,
            "lp_iteration_limit": lp_iteration_limit,
            "work_limit": work_limit,
            "verify_mps": verify_mps,
            "instance_override": instance_override,
        }
        if base_artifacts_dir is not None:
            base_kw["artifacts_dir"] = base_artifacts_dir
        if cand_artifacts_dir is not None:
            cand_kw["artifacts_dir"] = cand_artifacts_dir
        if rep_stem is not None:
            base_kw["artifact_name"] = rep_stem
            cand_kw["artifact_name"] = rep_stem

        if (pair_idx + rep_idx) % 2 == 0:
            b_runs.append(run_solver_eval(mps, base_bin, **base_kw))
            c_runs.append(run_solver_eval(mps, cand_bin, **cand_kw))
        else:
            c_runs.append(run_solver_eval(mps, cand_bin, **cand_kw))
            b_runs.append(run_solver_eval(mps, base_bin, **base_kw))
    return _median_repeat_result(b_runs), _median_repeat_result(c_runs)


def run_interleaved_permuted_pair(
    pair_idx: int,
    orig_mps: Path,
    base_bin: Path,
    cand_bin: Path,
    *,
    order_id: int = 0,
    time_limit: float,
    seed: int,
    solu_map: dict[str, tuple[str, float | None]],
    disable: str | None = None,
    deterministic: bool = False,
    node_limit: int | None = None,
    lp_iteration_limit: int | None = None,
    work_limit: int | None = None,
    base_artifacts_dir: Path | None = None,
    cand_artifacts_dir: Path | None = None,
    repeats: int = 1,
) -> tuple[bench.RunResult, bench.RunResult, str]:
    """Materializes one permuted MPS file and runs baseline/candidate interleaved on it."""
    orig_mps = orig_mps.resolve()
    inst = bench.instance_name(orig_mps)
    stem = bench.artifact_stem(inst, order_id=order_id)
    with tempfile.TemporaryDirectory(prefix="gate_perm_pair_") as td:
        input_mps, _orig_sha, input_sha = mps_permute.materialize_permuted_mps(
            orig_mps, order_id, Path(td)
        )
        b, c = run_interleaved_pair(
            pair_idx,
            input_mps,
            base_bin,
            cand_bin,
            time_limit=time_limit,
            seed=seed,
            solu_map=solu_map,
            disable=disable,
            deterministic=deterministic,
            node_limit=node_limit,
            lp_iteration_limit=lp_iteration_limit,
            work_limit=work_limit,
            verify_mps=orig_mps,
            instance_override=inst,
            base_artifacts_dir=base_artifacts_dir,
            cand_artifacts_dir=cand_artifacts_dir,
            artifact_name=stem,
            repeats=repeats,
        )
        return b, c, input_sha


def run_stage2(args: argparse.Namespace) -> int:
    order_data = load_stratified_order(args.order_json)
    panel = getattr(args, "panel", "order_240")
    try:
        orders = parse_orders(getattr(args, "orders", "0"))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    use_permuted = orders != [0]

    raw_batches = [int(tok.strip()) for tok in args.batches.split(",") if tok.strip()]
    if panel == "hard_long":
        max_req = max(raw_batches) if raw_batches else DEFAULT_HARD_LONG_N
        order = select_hard_long_panel(order_data, n=max_req)
    else:
        order = list(order_data["order_240"])
    batch_sizes = tuple(sorted({min(b, len(order)) for b in raw_batches if b > 0}))
    if not batch_sizes:
        print("error: --batches must specify at least one positive integer", file=sys.stderr)
        return 2

    solver_bin = args.solver_bin.resolve()
    if not solver_bin.exists():
        print(f"error: solver binary not found at {solver_bin}", file=sys.stderr)
        return 2

    baseline_bin: Path | None = (
        args.baseline_bin.resolve() if getattr(args, "baseline_bin", None) is not None else None
    )
    if baseline_bin is not None:
        if not baseline_bin.exists():
            print(f"error: baseline binary not found at {baseline_bin}", file=sys.stderr)
            return 2
    elif args.baseline_csv is None:
        print(
            "error: `gate.py stage2` requires --baseline-csv or --baseline-bin",
            file=sys.stderr,
        )
        return 2

    deterministic = bool(getattr(args, "deterministic", False))
    node_limit: int | None = getattr(args, "node_limit", None)
    lp_iteration_limit: int | None = getattr(args, "lp_iteration_limit", None)
    work_limit: int | None = getattr(args, "work_limit", None)
    if deterministic and node_limit is None and lp_iteration_limit is None and work_limit is None:
        print(
            "error: `gate.py stage2 --deterministic` requires --node-limit, --lp-iteration-limit, "
            "or --work-limit (because `edt-solver --deterministic` ignores --time-limit)",
            file=sys.stderr,
        )
        return 2
    collapse_untouched = bool(getattr(args, "collapse_untouched", False)) or deterministic
    primary_metric = getattr(args, "primary_metric", "pdi")
    repeats = int(getattr(args, "repeats", 1))
    if repeats < 1:
        print(f"error: --repeats must be >= 1 (got {repeats})", file=sys.stderr)
        return 2
    keep_raw = not bool(getattr(args, "no_raw_artifacts", False))

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = (
        args.out
        if args.out is not None
        else bench.BENCH_DIR / "results" / "latest" / f"stage2_{ts}.csv"
    )
    cand_run_id = out_path.stem
    cand_artifacts_dir = (out_path.parent / f"{cand_run_id}_artifacts") if keep_raw else None
    force_resume = bool(getattr(args, "force_resume", False))
    baseline_ref = baseline_bin if baseline_bin is not None else args.baseline_csv
    cand_meta = bench.build_run_metadata(
        solver_bin=solver_bin,
        time_limit_s=args.time_limit,
        seed=args.seed,
        jobs=args.jobs,
        threads=1,
        run_id=cand_run_id,
        raw_artifacts_dir=cand_artifacts_dir,
        cpu_starved_runs=0,
        node_limit=node_limit,
        lp_iteration_limit=lp_iteration_limit,
        work_limit=work_limit,
        disable=args.disable,
        deterministic=deterministic,
        baseline=bench._display_path(baseline_ref) if baseline_ref is not None else None,
        extra={
            "tool": "gate",
            "stage": "stage2",
            "panel": panel,
            "orders": orders,
            "batches": list(batch_sizes),
            "primary_metric": primary_metric,
            "collapse_untouched": collapse_untouched,
            "repeats": repeats,
        },
    )
    base_meta: dict | None = None
    base_out: Path | None = None
    base_artifacts_dir: Path | None = None
    base_results: list[bench.RunResult] = []
    base_perm_rows: list[tuple[int, str, bench.RunResult]] = []
    base_map: dict[tuple[str, int], bench.RunResult] = {}
    if baseline_bin is not None:
        base_out = (
            args.baseline_out
            if getattr(args, "baseline_out", None) is not None
            else out_path.with_name(f"{out_path.stem}_base{out_path.suffix}")
        )
        base_run_id = base_out.stem
        base_artifacts_dir = (base_out.parent / f"{base_run_id}_artifacts") if keep_raw else None
        base_meta = bench.build_run_metadata(
            solver_bin=baseline_bin,
            time_limit_s=args.time_limit,
            seed=args.seed,
            jobs=args.jobs,
            threads=1,
            run_id=base_run_id,
            raw_artifacts_dir=base_artifacts_dir,
            cpu_starved_runs=0,
            node_limit=node_limit,
            lp_iteration_limit=lp_iteration_limit,
            work_limit=work_limit,
            disable=None,
            deterministic=deterministic,
            baseline=None,
            extra={
                "tool": "gate",
                "stage": "stage2_baseline",
                "panel": panel,
                "orders": orders,
                "batches": list(batch_sizes),
                "repeats": repeats,
            },
        )
        if base_out.exists() and base_out.stat().st_size > 0:
            if not _guard_resume_csv(base_out, base_meta, force_resume=force_resume):
                return 2
            if use_permuted:
                loaded_b_map, _, loaded_b_h = load_permuted_results_csv(
                    base_out, solver_name=bench.RUST_SOLVER_NAME
                )
                for (inst, oid), r in loaded_b_map.items():
                    base_map[(inst, oid)] = r
                    base_perm_rows.append((oid, loaded_b_h.get((inst, oid), ""), r))
            else:
                loaded_b, _ = bench.load_resume_csv(base_out)
                for r in loaded_b:
                    if bench.is_rust_solver_name(r.solver):
                        base_results.append(r)
                        base_map[(r.instance, 0)] = r
            print(
                f"[Stage 2] Resuming baseline from {base_out} ({len(base_map)} completed rows)"
            )
    else:
        if use_permuted:
            base_map, base_orders, _ = load_permuted_results_csv(
                args.baseline_csv, solver_name=bench.RUST_SOLVER_NAME
            )
            missing_orders = [oid for oid in orders if oid not in set(base_orders)]
            if missing_orders:
                print(
                    f"error: baseline CSV {args.baseline_csv} is missing requested orders {missing_orders} "
                    f"(found {base_orders})",
                    file=sys.stderr,
                )
                return 2
        else:
            raw_base = load_solver_results_csv(args.baseline_csv, solver_name=bench.RUST_SOLVER_NAME)
            base_map = {(inst, 0): r for inst, r in raw_base.items()}

    all_results: list[bench.RunResult] = []
    cand_perm_rows: list[tuple[int, str, bench.RunResult]] = []
    cand_map: dict[tuple[str, int], bench.RunResult] = {}
    if out_path.exists() and out_path.stat().st_size > 0:
        if not _guard_resume_csv(out_path, cand_meta, force_resume=force_resume):
            return 2
        if use_permuted:
            loaded_c_map, _, loaded_c_h = load_permuted_results_csv(
                out_path, solver_name=bench.RUST_SOLVER_NAME
            )
            for (inst, oid), r in loaded_c_map.items():
                cand_map[(inst, oid)] = r
                cand_perm_rows.append((oid, loaded_c_h.get((inst, oid), ""), r))
        else:
            loaded, _ = bench.load_resume_csv(out_path)
            for r in loaded:
                if bench.is_rust_solver_name(r.solver):
                    all_results.append(r)
                    cand_map[(r.instance, 0)] = r
        print(f"[Stage 2] Resuming from {out_path} ({len(cand_map)} completed rows)")

    bench.write_run_metadata_atomic(out_path, cand_meta)
    if base_out is not None and base_meta is not None:
        bench.write_run_metadata_atomic(base_out, base_meta)

    solu_map = bench.parse_solu(bench.SOLU_FILE)
    sc_status = "ON" if _resolve_solchecker_bin() is not None else "OFF"
    mode_str = f"interleaved base={baseline_bin}" if baseline_bin is not None else f"base_csv={args.baseline_csv}"
    print(
        f"[Stage 2] panel={panel} | batches={list(batch_sizes)} | orders={orders} | primary={primary_metric} | "
        f"det={'ON' if deterministic else 'OFF'} | collapse={'ON' if collapse_untouched else 'OFF'} | "
        f"tl={args.time_limit}s | jobs={args.jobs} | seed={args.seed} | "
        f"solchecker={sc_status} | bin={solver_bin} | {mode_str} | disable={args.disable or 'none'}"
    )

    batch_reports: list[dict] = []
    final_verdict = "REJECT_NEUTRAL"
    final_reasons: list[str] = []
    num_looks = max(1, len(batch_sizes))

    for idx, bsize in enumerate(batch_sizes):
        target_names = order[:bsize]
        if baseline_bin is not None:
            pending_pairs = [
                (n, oid)
                for n in target_names
                for oid in orders
                if (n, oid) not in cand_map or (n, oid) not in base_map
            ]
        else:
            pending_pairs = [
                (n, oid) for n in target_names for oid in orders if (n, oid) not in cand_map
            ]
        if pending_pairs:
            pending_names = list(dict.fromkeys(n for n, _ in pending_pairs))
            mps_map = resolve_mps_paths(pending_names, jobs=max(2, args.jobs))
            task_list = [
                (n, oid, mps_map[n]) for n, oid in pending_pairs if n in mps_map
            ]
            print(
                f"  Running Batch {idx + 1} (prefix={bsize}, executing {len(task_list)} new (instance, order) runs) ..."
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                if baseline_bin is not None and base_out is not None:
                    if use_permuted:
                        fut_to_oid = {
                            pool.submit(
                                run_interleaved_permuted_pair,
                                p_idx,
                                mps,
                                baseline_bin,
                                solver_bin,
                                order_id=oid,
                                time_limit=args.time_limit,
                                seed=args.seed,
                                solu_map=solu_map,
                                disable=args.disable,
                                deterministic=deterministic,
                                node_limit=node_limit,
                                lp_iteration_limit=lp_iteration_limit,
                                work_limit=work_limit,
                                base_artifacts_dir=base_artifacts_dir,
                                cand_artifacts_dir=cand_artifacts_dir,
                                repeats=repeats,
                            ): oid
                            for p_idx, (_n, oid, mps) in enumerate(task_list)
                        }
                        for fut in concurrent.futures.as_completed(fut_to_oid):
                            oid = fut_to_oid[fut]
                            rb, rc, input_sha = fut.result()
                            base_map[(rb.instance, oid)] = rb
                            cand_map[(rc.instance, oid)] = rc
                            base_perm_rows.append((oid, input_sha, rb))
                            cand_perm_rows.append((oid, input_sha, rc))
                            write_permuted_csv_atomic(base_out, base_perm_rows)
                            write_permuted_csv_atomic(out_path, cand_perm_rows)
                    else:
                        futs = [
                            pool.submit(
                                run_interleaved_pair,
                                p_idx,
                                mps,
                                baseline_bin,
                                solver_bin,
                                time_limit=args.time_limit,
                                seed=args.seed,
                                solu_map=solu_map,
                                disable=args.disable,
                                deterministic=deterministic,
                                node_limit=node_limit,
                                lp_iteration_limit=lp_iteration_limit,
                                work_limit=work_limit,
                                base_artifacts_dir=base_artifacts_dir,
                                cand_artifacts_dir=cand_artifacts_dir,
                                repeats=repeats,
                            )
                            for p_idx, (_n, _oid, mps) in enumerate(task_list)
                        ]
                        for fut in concurrent.futures.as_completed(futs):
                            rb, rc = fut.result()
                            base_map[(rb.instance, 0)] = rb
                            cand_map[(rc.instance, 0)] = rc
                            base_results.append(rb)
                            all_results.append(rc)
                            bench.write_results_csv_atomic(base_out, base_results)
                            bench.write_results_csv_atomic(out_path, all_results)
                else:
                    if use_permuted:
                        fut_to_oid = {
                            pool.submit(
                                run_permuted_solver_eval,
                                mps,
                                solver_bin,
                                order_id=oid,
                                time_limit=args.time_limit,
                                seed=args.seed,
                                solu_map=solu_map,
                                disable=args.disable,
                                deterministic=deterministic,
                                node_limit=node_limit,
                                lp_iteration_limit=lp_iteration_limit,
                                work_limit=work_limit,
                                artifacts_dir=cand_artifacts_dir,
                                repeats=repeats,
                            ): oid
                            for _n, oid, mps in task_list
                        }
                        for fut in concurrent.futures.as_completed(fut_to_oid):
                            oid = fut_to_oid[fut]
                            r, input_sha = fut.result()
                            cand_map[(r.instance, oid)] = r
                            cand_perm_rows.append((oid, input_sha, r))
                            write_permuted_csv_atomic(out_path, cand_perm_rows)
                    else:
                        futs = [
                            pool.submit(
                                _run_repeated_solver_eval,
                                mps,
                                solver_bin,
                                repeats=repeats,
                                time_limit=args.time_limit,
                                seed=args.seed,
                                solu_map=solu_map,
                                disable=args.disable,
                                deterministic=deterministic,
                                node_limit=node_limit,
                                lp_iteration_limit=lp_iteration_limit,
                                work_limit=work_limit,
                                artifacts_dir=cand_artifacts_dir,
                            )
                            for _n, _oid, mps in task_list
                        ]
                        for fut in concurrent.futures.as_completed(futs):
                            r = fut.result()
                            cand_map[(r.instance, 0)] = r
                            all_results.append(r)
                            bench.write_results_csv_atomic(out_path, all_results)

        is_final = idx == len(batch_sizes) - 1
        allow_accept = (idx >= 1) or (len(batch_sizes) == 1)
        if use_permuted:
            rep = evaluate_stage2_permuted_batch(
                base_map,
                cand_map,
                target_names,
                orders,
                time_limit=args.time_limit,
                is_final_batch=is_final,
                allow_accept=allow_accept,
                n_boot=args.bootstrap_samples,
                boot_seed=args.bootstrap_seed,
                primary_metric=primary_metric,
                num_looks=num_looks,
                collapse_untouched=collapse_untouched,
            )
        else:
            single_base = {inst: r for (inst, oid), r in base_map.items() if oid == 0}
            single_cand = {inst: r for (inst, oid), r in cand_map.items() if oid == 0}
            rep = evaluate_stage2_batch(
                single_base,
                single_cand,
                target_names,
                time_limit=args.time_limit,
                is_final_batch=is_final,
                allow_accept=allow_accept,
                n_boot=args.bootstrap_samples,
                boot_seed=args.bootstrap_seed,
                primary_metric=primary_metric,
                num_looks=num_looks,
                collapse_untouched=collapse_untouched,
            )
        rep["batch_index"] = idx + 1
        rep["batch_size"] = bsize
        batch_reports.append(rep)
        final_verdict = rep["verdict"]
        final_reasons = list(rep["reasons"])

        print(
            f"  Batch {idx + 1} (n={rep['n_paired']}): verdict={rep['verdict']} | "
            f"dSolved={rep['delta_solved']:+d} dFeas={rep['delta_feasible']:+d} | "
            f"dPDI={_fmt_ci(rep['ci_pdi'], '+.4f')} | pre={rep['presolve_ratio']:.3f}x | "
            f"untouched={rep['n_untouched']} changed={rep['n_changed']}"
        )
        if rep["verdict"] in ("EARLY_REJECT", "ACCEPT", "REJECT_NEUTRAL"):
            break

    cand_starved = sum(1 for r in cand_map.values() if r.cpu_starved)
    cand_meta["cpu_starved_runs"] = cand_starved
    bench.write_run_metadata_atomic(out_path, cand_meta)
    if base_out is not None and base_meta is not None:
        base_meta["cpu_starved_runs"] = sum(1 for r in base_map.values() if r.cpu_starved)
        bench.write_run_metadata_atomic(base_out, base_meta)

    print_stage2_batch_table(batch_reports)
    print(f"\nStage 2 FINAL VERDICT: **{final_verdict}** ({'; '.join(final_reasons)})")
    print(f"Saved -> {out_path}")
    rc = 0 if final_verdict == "ACCEPT" else 1
    base_sha = (
        bench.file_sha256(baseline_bin)
        if baseline_bin is not None
        else _baseline_sha256_from_csv(args.baseline_csv)
    )
    last_rep = batch_reports[-1] if batch_reports else {}
    _append_gate_ledger(
        timestamp=ts,
        stage="stage2",
        verdict=final_verdict,
        exit_code=rc,
        candidate_bin=solver_bin,
        baseline_path=baseline_ref,
        baseline_sha256=base_sha,
        limits={
            "time_limit_s": args.time_limit,
            "node_limit": node_limit,
            "lp_iteration_limit": lp_iteration_limit,
            "work_limit": work_limit,
            "seed": args.seed,
            "orders": orders,
            "panel": panel,
            "batches": list(batch_sizes),
            "deterministic": deterministic,
            "repeats": repeats,
        },
        jobs=args.jobs,
        disable=args.disable,
        out_path=out_path,
        run_id=cand_run_id,
        raw_artifacts_dir=cand_artifacts_dir,
        cpu_starved_runs=cand_starved,
        extra={
            "decision_batch": last_rep.get("batch_size"),
            "primary_metric": primary_metric,
            "collapse_untouched": collapse_untouched,
            "candidate_failures": last_rep.get("candidate_failures", 0),
            "delta_solved": last_rep.get("delta_solved"),
            "delta_feasible": last_rep.get("delta_feasible"),
            "n_untouched": last_rep.get("n_untouched"),
            "n_changed": last_rep.get("n_changed"),
            "divergence_counts": last_rep.get("divergence_counts"),
            "sgm_ratio_changed": last_rep.get("sgm_ratio_changed"),
            "untouched_cpu_ratio": last_rep.get("untouched_cpu_ratio"),
            "ci_untouched_cpu_ratio": last_rep.get("ci_untouched_cpu_ratio"),
            "top_regressed_components": last_rep.get("top_regressed_components"),
            "top_improved_components": last_rep.get("top_improved_components"),
            "unsolved_bounds": last_rep.get("unsolved_bounds"),
            "per_order": last_rep.get("per_order"),
            "reasons": final_reasons,
        },
    )
    return rc


def run_compare(args: argparse.Namespace) -> int:
    order_data = load_stratified_order(args.order_json)
    panel = getattr(args, "panel", "order_240")
    batch_sizes = tuple(
        sorted({int(tok.strip()) for tok in args.batches.split(",") if tok.strip()})
    )
    if panel == "hard_long":
        max_req = max(batch_sizes) if batch_sizes else DEFAULT_HARD_LONG_N
        order = select_hard_long_panel(order_data, n=max_req)
    else:
        order = list(order_data["order_240"])

    base_perm, base_orders, _ = load_permuted_results_csv(args.baseline_csv, solver_name=args.solver)
    cand_perm, cand_orders, _ = load_permuted_results_csv(args.candidate_csv, solver_name=args.solver)
    shared_orders = [o for o in base_orders if o in set(cand_orders)]
    if getattr(args, "orders", None):
        try:
            shared_orders = parse_orders(args.orders)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if not shared_orders:
        shared_orders = [0]

    if shared_orders == [0]:
        base_map = {inst: r for (inst, oid), r in base_perm.items() if oid == 0}
        cand_map = {inst: r for (inst, oid), r in cand_perm.items() if oid == 0}
        replay = replay_sequential_batches(
            base_map,
            cand_map,
            order,
            batch_sizes=batch_sizes,
            time_limit=args.time_limit,
            n_boot=args.bootstrap_samples,
            boot_seed=args.bootstrap_seed,
            primary_metric=args.primary_metric,
            collapse_untouched=args.collapse_untouched,
        )
    else:
        replay = replay_sequential_permuted_batches(
            base_perm,
            cand_perm,
            order,
            shared_orders,
            batch_sizes=batch_sizes,
            time_limit=args.time_limit,
            n_boot=args.bootstrap_samples,
            boot_seed=args.bootstrap_seed,
            primary_metric=args.primary_metric,
            collapse_untouched=args.collapse_untouched,
        )

    print(
        f"## Stage 2 Sequential Replay: `{args.baseline_csv.name}` -> `{args.candidate_csv.name}` "
        f"(panel={panel}, orders={shared_orders}, primary={args.primary_metric}, "
        f"collapse={args.collapse_untouched}, B={args.bootstrap_samples}, seed={args.bootstrap_seed})"
    )
    print_stage2_batch_table(replay["batches"])
    print(
        f"\nSequential Gate Decision: **{replay['verdict']}** at batch **n={replay['decision_batch']}** "
        f"({'; '.join(replay['reasons'])})"
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON -> {args.json_out}")

    return 0


# =============================================================================
# 7. Anchor Subcommand (3-Seed 30s Ground-Truth Confirmation & Noise Floor)
# =============================================================================


def load_anchor_permuted_csv(
    path: Path,
) -> tuple[list[tuple[int, int, str, bench.RunResult]], set[tuple[str, int, int]]]:
    """Loads multi-seed, multi-order anchor CSV rows deduplicated by `(instance, seed, order_id)`."""
    resolved = resolve_input_path(path)
    rows: list[tuple[int, int, str, bench.RunResult]] = []
    done: set[tuple[str, int, int]] = set()
    if not resolved.exists() or resolved.stat().st_size == 0:
        return rows, done
    with resolved.open("r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            inst = (raw.get("instance") or "").strip()
            if not inst:
                continue
            seed_val = bench._parse_opt_int(raw.get("seed"))
            seed = seed_val if seed_val is not None else 42
            order_val = bench._parse_opt_int(raw.get("order_id"))
            oid = order_val if order_val is not None else 0
            if not raw.get("solver"):
                raw["solver"] = bench.RUST_SOLVER_NAME
            if not bench.is_rust_solver_name(raw["solver"]):
                continue
            key = (inst, seed, oid)
            if key in done:
                continue
            done.add(key)
            rows.append((seed, oid, (raw.get("input_sha256") or "").strip(), bench.csv_row_to_result(raw)))
    return rows, done


def load_anchor_csv(path: Path) -> tuple[list[tuple[int, bench.RunResult]], set[tuple[str, int]]]:
    """Loads multi-seed anchor CSV rows (`(seed, RunResult)`)."""
    resolved = resolve_input_path(path)
    rows: list[tuple[int, bench.RunResult]] = []
    done: set[tuple[str, int]] = set()
    if not resolved.exists() or resolved.stat().st_size == 0:
        return rows, done
    with resolved.open("r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            inst = (raw.get("instance") or "").strip()
            if not inst:
                continue
            seed_val = bench._parse_opt_int(raw.get("seed"))
            seed = seed_val if seed_val is not None else 42
            if not raw.get("solver"):
                raw["solver"] = bench.RUST_SOLVER_NAME
            if not bench.is_rust_solver_name(raw["solver"]):
                continue
            key = (inst, seed)
            if key in done:
                continue
            done.add(key)
            rows.append((seed, bench.csv_row_to_result(raw)))
    return rows, done


def write_anchor_csv_atomic(path: Path, rows: list[tuple[int, bench.RunResult]]) -> None:
    dict_rows = []
    for seed, r in rows:
        d = bench.result_to_csv_row(r)
        d["seed"] = seed
        dict_rows.append(d)
    _write_dict_csv_atomic(path, ANCHOR_CSV_FIELDNAMES, dict_rows)


def summarize_anchor_seeds(
    rows: list[tuple[int, bench.RunResult]],
    seeds: list[int],
    time_limit: float,
) -> dict:
    """Computes per-seed metrics and cross-seed standard deviation (measured noise floor)."""
    by_seed: dict[int, list[bench.RunResult]] = {s: [] for s in seeds}
    for s, r in rows:
        by_seed.setdefault(s, []).append(r)

    per_seed: list[dict] = []
    for s in seeds:
        srows = by_seed.get(s, [])
        n = len(srows)
        solved = sum(1 for r in srows if _is_verified_solved(r))
        fails = sum(1 for r in srows if _is_failed(r))
        feas = sum(1 for r in srows if _has_feasible_or_infeasible_proof(r))
        times = [
            min(r.wall_time_s, time_limit) if _is_verified_solved(r) else time_limit
            for r in srows
        ]
        nodes = [float(max(0, r.nodes)) for r in srows if r.nodes is not None]
        gaps = [
            float(r.gap_pct)
            for r in srows
            if (not _is_verified_solved(r)) and r.gap_pct is not None and math.isfinite(r.gap_pct)
        ]
        pdis = [
            float(r.primal_dual_integral)
            for r in srows
            if r.primal_dual_integral is not None and math.isfinite(r.primal_dual_integral)
        ]
        per_seed.append(
            {
                "seed": s,
                "n": n,
                "solved": solved,
                "failures": fails,
                "feasible": feas,
                "sgm_time_s": bench.shifted_geom_mean(times, shift=10.0) if times else 0.0,
                "sgm_nodes": bench.shifted_geom_mean(nodes, shift=100.0) if nodes else 0.0,
                "mean_gap_pct": (sum(gaps) / len(gaps)) if gaps else 0.0,
                "mean_pdi": (sum(pdis) / len(pdis)) if pdis else 0.0,
            }
        )

    def _mean_std(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "std": 0.0}
        mean_v = sum(vals) / len(vals)
        std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        return {"mean": mean_v, "std": std_v}

    noise_floor = {
        "solved": _mean_std([float(x["solved"]) for x in per_seed]),
        "feasible": _mean_std([float(x["feasible"]) for x in per_seed]),
        "sgm_time_s": _mean_std([float(x["sgm_time_s"]) for x in per_seed]),
        "sgm_nodes": _mean_std([float(x["sgm_nodes"]) for x in per_seed]),
        "mean_gap_pct": _mean_std([float(x["mean_gap_pct"]) for x in per_seed]),
        "mean_pdi": _mean_std([float(x["mean_pdi"]) for x in per_seed]),
    }
    return {"per_seed": per_seed, "noise_floor": noise_floor}


def run_anchor(args: argparse.Namespace) -> int:
    order_data = load_stratified_order(args.order_json)
    panel = getattr(args, "panel", "anchor_60")
    try:
        orders = parse_orders(getattr(args, "orders", "0"))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    use_permuted = orders != [0]

    if panel == "hard_long":
        target_n = args.n if args.n is not None else DEFAULT_HARD_LONG_N
        names = select_hard_long_panel(order_data, n=target_n)
    else:
        names = list(order_data["anchor_60"])
        if args.n is not None:
            names = names[: args.n]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    solver_bin = args.solver_bin
    if not solver_bin.exists():
        print(f"error: solver binary not found at {solver_bin}", file=sys.stderr)
        return 2

    anchor_base_rows: list[tuple[int, bench.RunResult]] | None = None
    if args.baseline_csv is not None:
        if use_permuted:
            base_perm_rows, _ = load_anchor_permuted_csv(args.baseline_csv)
            order_set = set(orders)
            found_orders = {o_v for _s_v, o_v, _h_v, _r_v in base_perm_rows}
            missing_orders = [oid for oid in orders if oid not in found_orders]
            if missing_orders:
                print(
                    f"error: anchor baseline CSV {args.baseline_csv} is missing requested orders "
                    f"{missing_orders} (found {sorted(found_orders)})",
                    file=sys.stderr,
                )
                return 2
            anchor_base_rows = [
                (s_v, r_v) for s_v, o_v, _h_v, r_v in base_perm_rows if o_v in order_set
            ]
        else:
            anchor_base_rows, _ = load_anchor_csv(args.baseline_csv)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = (
        args.out
        if args.out is not None
        else bench.BENCH_DIR / "results" / "latest" / f"anchor60_{ts}.csv"
    )
    keep_raw = not bool(getattr(args, "no_raw_artifacts", False))
    anc_run_id = out_path.stem
    anc_artifacts_dir = (out_path.parent / f"{anc_run_id}_artifacts") if keep_raw else None
    force_resume = bool(getattr(args, "force_resume", False))
    anc_meta = bench.build_run_metadata(
        solver_bin=solver_bin,
        time_limit_s=args.time_limit,
        seed=seeds,
        jobs=args.jobs,
        threads=1,
        run_id=anc_run_id,
        raw_artifacts_dir=anc_artifacts_dir,
        cpu_starved_runs=0,
        node_limit=None,
        lp_iteration_limit=None,
        disable=args.disable,
        deterministic=False,
        baseline=bench._display_path(args.baseline_csv) if args.baseline_csv is not None else None,
        extra={
            "tool": "gate",
            "stage": "anchor",
            "panel": panel,
            "orders": orders,
            "seeds": seeds,
            "n": len(names),
        },
    )

    all_rows: list[tuple[int, bench.RunResult]] = []
    perm_rows: list[tuple[int, int, str, bench.RunResult]] = []
    completed: set[tuple[str, int, int]] = set()
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        if not _guard_resume_csv(out_path, anc_meta, force_resume=force_resume):
            return 2
        if use_permuted:
            loaded_perm, done_triples = load_anchor_permuted_csv(out_path)
            perm_rows.extend(loaded_perm)
            completed.update(done_triples)
            all_rows.extend((s_v, r_v) for s_v, _o_v, _h_v, r_v in loaded_perm)
        else:
            loaded_rows, done_pairs = load_anchor_csv(out_path)
            all_rows.extend(loaded_rows)
            for inst, s in done_pairs:
                completed.add((inst, s, 0))
        print(f"[Anchor] Resuming from {out_path} ({len(completed)} completed rows)")

    bench.write_run_metadata_atomic(out_path, anc_meta)

    solu_map = bench.parse_solu(bench.SOLU_FILE)
    mps_map = resolve_mps_paths(names, jobs=max(2, args.jobs))
    sc_status = "ON" if _resolve_solchecker_bin() is not None else "OFF"
    print(
        f"[Anchor] panel={panel} | n={len(names)} | seeds={seeds} | orders={orders} | "
        f"tl={args.time_limit}s | jobs={args.jobs} | solchecker={sc_status} | "
        f"bin={solver_bin} | disable={args.disable or 'none'}"
    )

    def _write_anchor_perm(path: Path) -> None:
        dict_rows = []
        for s_v, o_v, h_v, r_v in perm_rows:
            d = bench.result_to_csv_row(r_v)
            d["seed"] = s_v
            d["order_id"] = o_v
            d["input_sha256"] = h_v
            dict_rows.append(d)
        _write_dict_csv_atomic(path, ANCHOR_PERMUTED_CSV_FIELDNAMES, dict_rows)

    tasks = [
        (s, oid, mps_map[n])
        for s in seeds
        for oid in orders
        for n in names
        if n in mps_map and (n, s, oid) not in completed
    ]
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            if use_permuted:
                fut_to_key = {
                    pool.submit(
                        run_permuted_solver_eval,
                        mps,
                        solver_bin,
                        order_id=oid,
                        time_limit=args.time_limit,
                        seed=s,
                        solu_map=solu_map,
                        disable=args.disable,
                        artifacts_dir=anc_artifacts_dir,
                        artifact_name=bench.artifact_stem(
                            bench.instance_name(mps), order_id=oid, seed_tag=s
                        ),
                    ): (s, oid)
                    for s, oid, mps in tasks
                }
                for fut in concurrent.futures.as_completed(fut_to_key):
                    s, oid = fut_to_key[fut]
                    r, input_sha = fut.result()
                    perm_rows.append((s, oid, input_sha, r))
                    all_rows.append((s, r))
                    completed.add((r.instance, s, oid))
                    _write_anchor_perm(out_path)
            else:
                fut_to_seed = {
                    pool.submit(
                        run_solver_eval,
                        mps,
                        solver_bin,
                        time_limit=args.time_limit,
                        seed=s,
                        solu_map=solu_map,
                        disable=args.disable,
                        artifacts_dir=anc_artifacts_dir,
                        artifact_name=bench.artifact_stem(bench.instance_name(mps), seed_tag=s),
                    ): s
                    for s, _oid, mps in tasks
                }
                for fut in concurrent.futures.as_completed(fut_to_seed):
                    s = fut_to_seed[fut]
                    r = fut.result()
                    all_rows.append((s, r))
                    completed.add((r.instance, s, 0))
                    write_anchor_csv_atomic(out_path, all_rows)
    else:
        if use_permuted:
            _write_anchor_perm(out_path)
        else:
            write_anchor_csv_atomic(out_path, all_rows)

    summary = summarize_anchor_seeds(all_rows, seeds, args.time_limit)
    print("\n### Anchor-60 Per-Seed Summary & Cross-Seed Noise Floor")
    print("| Seed | Run | Solved | Fail | Feasible | SGM Time (10s) | SGM Nodes (100) | Mean Gap | Mean PDI |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["per_seed"]:
        print(
            f"| {row['seed']} | {row['n']} | {row['solved']}/{row['n']} | {row['failures']} | "
            f"{row['feasible']}/{row['n']} | {row['sgm_time_s']:.3f}s | {row['sgm_nodes']:.1f} | "
            f"{row['mean_gap_pct']:.2f}% | {row['mean_pdi']:.4f} |"
        )
    nf = summary["noise_floor"]
    runs_per_seed = len(names) * len(orders)
    print(
        f"| **Mean ± Std** | {runs_per_seed} | "
        f"{nf['solved']['mean']:.2f} ± {nf['solved']['std']:.2f} | — | "
        f"{nf['feasible']['mean']:.2f} ± {nf['feasible']['std']:.2f} | "
        f"{nf['sgm_time_s']['mean']:.3f} ± {nf['sgm_time_s']['std']:.3f}s | "
        f"{nf['sgm_nodes']['mean']:.1f} ± {nf['sgm_nodes']['std']:.1f} | "
        f"{nf['mean_gap_pct']['mean']:.2f} ± {nf['mean_gap_pct']['std']:.2f}% | "
        f"{nf['mean_pdi']['mean']:.4f} ± {nf['mean_pdi']['std']:.4f} |"
    )

    if anchor_base_rows is not None:
        base_summary = summarize_anchor_seeds(anchor_base_rows, seeds, args.time_limit)
        bnf = base_summary["noise_floor"]
        print("\n### Anchor-60 Paired 3-Seed Delta (Candidate - Baseline)")
        print(
            f"- Solved   : {bnf['solved']['mean']:.2f} -> {nf['solved']['mean']:.2f} "
            f"({nf['solved']['mean'] - bnf['solved']['mean']:+.2f}, noise_std={bnf['solved']['std']:.2f})"
        )
        print(
            f"- Feasible : {bnf['feasible']['mean']:.2f} -> {nf['feasible']['mean']:.2f} "
            f"({nf['feasible']['mean'] - bnf['feasible']['mean']:+.2f}, noise_std={bnf['feasible']['std']:.2f})"
        )
        print(
            f"- SGM Time : {bnf['sgm_time_s']['mean']:.3f}s -> {nf['sgm_time_s']['mean']:.3f}s "
            f"({nf['sgm_time_s']['mean'] - bnf['sgm_time_s']['mean']:+.3f}s, noise_std={bnf['sgm_time_s']['std']:.3f}s)"
        )
        print(
            f"- Mean PDI : {bnf['mean_pdi']['mean']:.4f} -> {nf['mean_pdi']['mean']:.4f} "
            f"({nf['mean_pdi']['mean'] - bnf['mean_pdi']['mean']:+.4f}, noise_std={bnf['mean_pdi']['std']:.4f})"
        )

    anc_starved = sum(1 for _s, r in all_rows if r.cpu_starved)
    anc_meta["cpu_starved_runs"] = anc_starved
    bench.write_run_metadata_atomic(out_path, anc_meta)

    total_fails = sum(x["failures"] for x in summary["per_seed"])
    verdict = "FAIL" if total_fails > 0 else "PASS"
    rc = 1 if total_fails > 0 else 0
    _append_gate_ledger(
        timestamp=ts,
        stage="anchor",
        verdict=verdict,
        exit_code=rc,
        candidate_bin=solver_bin,
        baseline_path=args.baseline_csv,
        baseline_sha256=_baseline_sha256_from_csv(args.baseline_csv),
        limits={
            "time_limit_s": args.time_limit,
            "node_limit": None,
            "lp_iteration_limit": None,
            "seeds": seeds,
            "orders": orders,
            "panel": panel,
            "n": len(names),
            "deterministic": False,
        },
        jobs=args.jobs,
        disable=args.disable,
        out_path=out_path,
        run_id=anc_run_id,
        raw_artifacts_dir=anc_artifacts_dir,
        cpu_starved_runs=anc_starved,
        extra={
            "failures": total_fails,
            "mean_solved": round(nf["solved"]["mean"], 3),
            "mean_feasible": round(nf["feasible"]["mean"], 3),
            "mean_pdi": round(nf["mean_pdi"]["mean"], 4),
        },
    )
    print(f"\nSaved -> {out_path}")
    return rc


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================


def run_stratify(args: argparse.Namespace) -> int:
    manifest_path = resolve_input_path(args.manifest)
    if not manifest_path.exists():
        print(f"error: manifest not found at {args.manifest}", file=sys.stderr)
        return 2
    names = [
        bench.instance_name(Path(line.strip()))
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    results_by_inst = load_all_solvers_csv(args.source_csv)
    payload = build_stratified_order(
        names,
        results_by_inst,
        source_manifest=bench._display_path(manifest_path),
        source_csv="benchmarks/results/latest/" + args.source_csv.name,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Generated stratified Tier 2 order -> {args.out} ({payload['total_instances']} instances)")
    print(f"Strata totals: {payload['strata_counts']}")
    print("\n| Prefix | fast_solvable | rival_solvable | root_lp_stuck | hard_tree (feas / miss) | Unique Families |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for k in ("24", "48", "96", "240"):
        if k in payload["prefix_summary"]:
            ps = payload["prefix_summary"][k]
            print(
                f"| {ps['n']} | {ps['fast_solvable']} | {ps['rival_solvable']} | "
                f"{ps['root_lp_stuck']} | {ps['hard_tree']} ({ps['hard_tree_has_feasible']}/{ps['hard_tree_missing_feasible']}) | "
                f"{ps['unique_families']} |"
            )
    anc = payload["anchor_summary"]
    print(
        f"\nAnchor-60: n={anc['n']} (fast={anc['fast_solvable']}, rival={anc['rival_solvable']}, "
        f"root_stuck={anc['root_lp_stuck']}, hard={anc['hard_tree']} "
        f"[{anc['hard_tree_has_feasible']} feas / {anc['hard_tree_missing_feasible']} miss], "
        f"families={anc['unique_families']})"
    )
    print(f"LP-stuck list (`lp_stuck_56`): {len(payload['lp_stuck_56'])} instances")
    return 0


STAGE3_SOLVED_STATUSES = frozenset({"OPTIMAL", "INFEASIBLE", "UNBOUNDED"})


def _parse_opt_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _row_failed(row: dict[str, str]) -> bool:
    for col in ("check_ok", "solchecker_ok", "solu_ok"):
        val = (row.get(col) or "").strip().lower()
        if val == "false":
            return True
    return bool((row.get("errors") or "").strip())


def _row_solved(row: dict[str, str]) -> bool:
    return (not _row_failed(row)) and (row.get("status") in STAGE3_SOLVED_STATUSES)


def evaluate_stage3_ab(
    csv_path: Path,
    *,
    time_limit: float = 60.0,
    solu_path: Path = bench.SOLU_FILE,
    base_solver: str = "base",
    cand_solver: str = "cand",
) -> dict:
    """Computes paired Stage 3 A/B metrics from a Modal `--mode ab` CSV."""
    solu_map = bench.parse_solu(solu_path) if solu_path.exists() else {}
    by_pair: dict[tuple[str, str], dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_pair[(row["instance"], row["solver"])] = row

    insts = sorted(
        {i for (i, s) in by_pair if s == base_solver}
        & {i for (i, s) in by_pair if s == cand_solver}
    )

    def arm_times(arm: str) -> list[float]:
        out: list[float] = []
        for inst in insts:
            r = by_pair[(inst, arm)]
            wt = _parse_opt_float(r.get("wall_time_s"))
            if _row_solved(r) and wt is not None:
                out.append(min(wt, time_limit))
            else:
                out.append(time_limit)
        return out

    base_solved = [i for i in insts if _row_solved(by_pair[(i, base_solver)])]
    cand_solved = [i for i in insts if _row_solved(by_pair[(i, cand_solver)])]
    base_fails = [i for i in insts if _row_failed(by_pair[(i, base_solver)])]
    cand_fails = [i for i in insts if _row_failed(by_pair[(i, cand_solver)])]

    solved_to_unsolved = [i for i in insts if i in base_solved and i not in cand_solved]
    unsolved_to_solved = [i for i in insts if i not in base_solved and i in cand_solved]

    common_unsolved_base_gaps: list[float] = []
    common_unsolved_cand_gaps: list[float] = []
    base_pdis: list[float] = []
    cand_pdis: list[float] = []
    base_rgcs: list[float] = []
    cand_rgcs: list[float] = []

    for inst in insts:
        rb = by_pair[(inst, base_solver)]
        rc = by_pair[(inst, cand_solver)]
        bp = _parse_opt_float(rb.get("primal_dual_integral"))
        cp = _parse_opt_float(rc.get("primal_dual_integral"))
        if bp is not None and cp is not None:
            base_pdis.append(bp)
            cand_pdis.append(cp)

        if (not _row_solved(rb)) and (not _row_solved(rc)):
            bg = _parse_opt_float(rb.get("gap_pct"))
            cg = _parse_opt_float(rc.get("gap_pct"))
            if bg is not None and cg is not None:
                common_unsolved_base_gaps.append(bg)
                common_unsolved_cand_gaps.append(cg)

        solu = solu_map.get(inst)
        if solu is not None and solu.kind == "opt" and solu.value is not None:
            opt_v = solu.value
            for r, acc in ((rb, base_rgcs), (rc, cand_rgcs)):
                b0 = _parse_opt_float(r.get("root_lp_bound"))
                b1 = _parse_opt_float(r.get("root_bound_after_cuts"))
                if b0 is not None and b1 is not None and abs(opt_v - b0) > 1e-6:
                    acc.append((b1 - b0) / (opt_v - b0))

    def _mean(vals: list[float]) -> float | None:
        return (sum(vals) / len(vals)) if vals else None

    def _median(vals: list[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])

    return {
        "n": len(insts),
        "time_limit_s": time_limit,
        "base": {
            "solved": len(base_solved),
            "failures": len(base_fails),
            "sgm10_s": bench.shifted_geom_mean(arm_times(base_solver), shift=10.0),
            "mean_common_unsolved_gap_pct": _mean(common_unsolved_base_gaps),
            "mean_pdi": _mean(base_pdis),
            "root_gap_closed_median": _median(base_rgcs),
            "root_gap_closed_mean": _mean(base_rgcs),
            "root_gap_closed_zeros": sum(1 for g in base_rgcs if g < 1e-6),
        },
        "cand": {
            "solved": len(cand_solved),
            "failures": len(cand_fails),
            "sgm10_s": bench.shifted_geom_mean(arm_times(cand_solver), shift=10.0),
            "mean_common_unsolved_gap_pct": _mean(common_unsolved_cand_gaps),
            "mean_pdi": _mean(cand_pdis),
            "root_gap_closed_median": _median(cand_rgcs),
            "root_gap_closed_mean": _mean(cand_rgcs),
            "root_gap_closed_zeros": sum(1 for g in cand_rgcs if g < 1e-6),
        },
        "common_unsolved_with_gap": len(common_unsolved_base_gaps),
        "measurable_root_gap_closed": min(len(base_rgcs), len(cand_rgcs)),
        "solved_to_unsolved": solved_to_unsolved,
        "unsolved_to_solved": unsolved_to_solved,
    }


def print_stage3_report(rep: dict) -> None:
    b = rep["base"]
    c = rep["cand"]

    def _fmt(v: float | None, suffix: str = "") -> str:
        return f"{v:.3f}{suffix}" if v is not None else "—"

    print(
        f"\n### Stage 3 Paired A/B Report (n={rep['n']}, limit={rep['time_limit_s']}s)"
    )
    print("| Metric | Base | Cand | Delta |")
    print("| :--- | ---: | ---: | ---: |")
    print(f"| Solved | {b['solved']}/{rep['n']} | {c['solved']}/{rep['n']} | {c['solved'] - b['solved']:+d} |")
    print(f"| Failures | {b['failures']} | {c['failures']} | {c['failures'] - b['failures']:+d} |")
    print(
        f"| SGM10s | {b['sgm10_s']:.3f}s | {c['sgm10_s']:.3f}s | "
        f"{c['sgm10_s'] - b['sgm10_s']:+.3f}s |"
    )
    bg = b["mean_common_unsolved_gap_pct"]
    cg = c["mean_common_unsolved_gap_pct"]
    dg = f"{cg - bg:+.2f}pp" if (bg is not None and cg is not None) else "—"
    print(
        f"| Mean gap (common unsolved, n={rep['common_unsolved_with_gap']}) | "
        f"{_fmt(bg, '%')} | {_fmt(cg, '%')} | {dg} |"
    )
    bp = b["mean_pdi"]
    cp = c["mean_pdi"]
    dp = f"{cp - bp:+.3f}" if (bp is not None and cp is not None) else "—"
    print(f"| Mean PDI | {_fmt(bp)} | {_fmt(cp)} | {dp} |")
    bm = b["root_gap_closed_median"]
    cm = c["root_gap_closed_median"]
    dm = f"{cm - bm:+.3f}" if (bm is not None and cm is not None) else "—"
    print(
        f"| Root gap closed median (n={rep['measurable_root_gap_closed']}) | "
        f"{_fmt(bm)} | {_fmt(cm)} | {dm} |"
    )
    bmean = b["root_gap_closed_mean"]
    cmean = c["root_gap_closed_mean"]
    dmean = f"{cmean - bmean:+.3f}" if (bmean is not None and cmean is not None) else "—"
    print(f"| Root gap closed mean | {_fmt(bmean)} | {_fmt(cmean)} | {dmean} |")
    print(
        f"| Root gap closed == 0 | {b['root_gap_closed_zeros']} | "
        f"{c['root_gap_closed_zeros']} | {c['root_gap_closed_zeros'] - b['root_gap_closed_zeros']:+d} |"
    )
    print(
        f"Transitions: unsolved -> solved = {rep['unsolved_to_solved'] or 'none'} | "
        f"solved -> unsolved = {rep['solved_to_unsolved'] or 'none'}"
    )


def run_stage3(args: argparse.Namespace) -> int:
    csv_path: Path
    if args.csv is not None:
        csv_path = args.csv
    else:
        if not args.base_build_key:
            raise SystemExit("error: `gate.py stage3` requires either --csv or --base-build-key")
        modal_bin = Path(args.modal_bin)
        if not modal_bin.exists():
            modal_bin = Path(shutil.which(args.modal_bin) or args.modal_bin)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = args.run_id or f"stage3_{args.panel}_{int(args.time_limit)}s_{ts}"
        cmd = [
            str(modal_bin),
            "run",
            str(bench.BENCH_DIR / "modal_run.py"),
            "--mode",
            "ab",
            "--time-limit",
            str(args.time_limit),
            "--seed",
            str(args.seed),
            "--base-build-key",
            args.base_build_key,
            "--run-id",
            run_id,
            "--download-dir",
            str(args.download_dir),
        ]
        if args.panel != "all":
            cmd.extend(["--panel", args.panel])
        else:
            cmd.extend(["--tier", "2"])
        print("Running Modal Stage 3:", " ".join(cmd))
        cp = subprocess.run(cmd, cwd=bench.ROOT)
        if cp.returncode != 0:
            return cp.returncode
        csv_path = Path(args.download_dir) / f"{run_id}.csv"

    if not csv_path.exists():
        raise SystemExit(f"error: Stage 3 CSV not found: {csv_path}")

    rep = evaluate_stage3_ab(csv_path, time_limit=args.time_limit)
    print_stage3_report(rep)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 1 if rep["cand"]["failures"] > 0 else 0


def _add_common_runner_args(
    parser: argparse.ArgumentParser,
    *,
    default_bin: Path,
    default_jobs: int,
    include_seed: bool = True,
) -> None:
    parser.add_argument("--solver-bin", type=Path, default=default_bin)
    parser.add_argument("--disable", type=str, default=None)
    parser.add_argument("--baseline-csv", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    if include_seed:
        parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=default_jobs)
    parser.add_argument("--order-json", type=Path, default=STRATIFIED_ORDER_PATH)
    parser.add_argument(
        "--no-raw-artifacts",
        action="store_true",
        help="Do not retain per-solve raw JSON/trace artifacts alongside the output CSV.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_strat = sub.add_parser(
        "stratify", help="Generate deterministic Tier 2 stratified order & sub-panels."
    )
    p_strat.add_argument("--manifest", type=Path, default=TIER2_MANIFEST)
    p_strat.add_argument("--source-csv", type=Path, default=DEFAULT_STRATIFY_SOURCE_CSV)
    p_strat.add_argument("--out", type=Path, default=STRATIFIED_ORDER_PATH)

    p_s0 = sub.add_parser("stage0", help="Fast subsystem micro-gates (presolve, root, lp56).")
    p_s0.add_argument("--mode", choices=["presolve", "root", "lp56"], required=True)
    p_s0.add_argument("--time-limit", type=float, default=None)
    p_s0.add_argument("--n", type=int, default=None)
    _add_common_runner_args(p_s0, default_bin=DEV_OPT_BIN, default_jobs=4)

    p_s1 = sub.add_parser("stage1", help="Noise-free deterministic fixed-work gate on stage1_48.")
    p_s1.add_argument("--n", type=int, default=None)
    p_s1.add_argument("--lp-iteration-limit", type=int, default=STAGE1_DEFAULT_LP_ITERATION_LIMIT)
    p_s1.add_argument("--work-limit", type=int, default=None)
    p_s1.add_argument("--time-limit", type=float, default=3.0)
    p_s1.add_argument("--save-baseline", action="store_true")
    _add_common_runner_args(p_s1, default_bin=DEV_OPT_BIN, default_jobs=4)

    p_s2 = sub.add_parser(
        "stage2",
        help="Sequential timed 10s batches with alpha-adjusted single-metric CI & early rejection.",
    )
    p_s2.add_argument("--batches", type=str, default="24,48")
    p_s2.add_argument("--orders", type=str, default="0")
    p_s2.add_argument("--panel", choices=list(STAGE2_PANELS), default="order_240")
    p_s2.add_argument("--time-limit", type=float, default=10.0)
    p_s2.add_argument("--node-limit", type=int, default=None)
    p_s2.add_argument("--lp-iteration-limit", type=int, default=None)
    p_s2.add_argument("--work-limit", type=int, default=None)
    p_s2.add_argument("--bootstrap-samples", type=int, default=2000)
    p_s2.add_argument("--bootstrap-seed", type=int, default=2026)
    p_s2.add_argument(
        "--primary-metric",
        choices=list(PRIMARY_METRICS),
        default="pdi",
        help="Single primary metric gated for ACCEPT (pdi, sgm_time, gap, or cpu_time).",
    )
    p_s2.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated runs per arm (takes median cpu_time_s when > 1).",
    )
    p_s2.add_argument(
        "--deterministic",
        action="store_true",
        help="Pass --deterministic to solver runs and enable untouched-pair collapse (requires --node-limit, --lp-iteration-limit, or --work-limit).",
    )
    p_s2.add_argument(
        "--collapse-untouched",
        action="store_true",
        help="Collapse untouched deterministic pairs to ratio=1.0 and zero delta_pdi/delta_gap_pp.",
    )
    p_s2.add_argument(
        "--baseline-bin",
        type=Path,
        default=None,
        help="Optional baseline binary for back-to-back alternating (B,C / C,B) interleaved A/B mode.",
    )
    p_s2.add_argument("--baseline-out", type=Path, default=None)
    p_s2.add_argument(
        "--force-resume",
        action="store_true",
        help="Allow resuming an existing Stage 2 CSV despite missing or mismatched provenance metadata.",
    )
    _add_common_runner_args(p_s2, default_bin=RELEASE_BIN, default_jobs=2)

    p_anc = sub.add_parser(
        "anchor", help="3-seed 30s ground-truth confirmation & noise floor on anchor_60."
    )
    p_anc.add_argument("--seeds", type=str, default="42,43,44")
    p_anc.add_argument("--orders", type=str, default="0")
    p_anc.add_argument("--panel", choices=list(ANCHOR_PANELS), default="anchor_60")
    p_anc.add_argument("--time-limit", type=float, default=30.0)
    p_anc.add_argument("--n", type=int, default=None)
    p_anc.add_argument("--resume", action="store_true")
    p_anc.add_argument(
        "--force-resume",
        action="store_true",
        help="Allow resuming an existing Anchor CSV despite missing or mismatched provenance metadata.",
    )
    _add_common_runner_args(p_anc, default_bin=RELEASE_BIN, default_jobs=2, include_seed=False)

    p_cmp = sub.add_parser(
        "compare", help="Offline Stage 2 sequential verdict & replay evaluator for two CSVs."
    )
    p_cmp.add_argument("--baseline-csv", type=Path, required=True)
    p_cmp.add_argument("--candidate-csv", type=Path, required=True)
    p_cmp.add_argument("--order-json", type=Path, default=STRATIFIED_ORDER_PATH)
    p_cmp.add_argument("--panel", choices=list(STAGE2_PANELS), default="order_240")
    p_cmp.add_argument("--orders", type=str, default=None)
    p_cmp.add_argument("--batches", type=str, default="24,48,96,240")
    p_cmp.add_argument("--time-limit", type=float, default=10.0)
    p_cmp.add_argument("--bootstrap-samples", type=int, default=2000)
    p_cmp.add_argument("--bootstrap-seed", type=int, default=2026)
    p_cmp.add_argument("--primary-metric", choices=list(PRIMARY_METRICS), default="pdi")
    p_cmp.add_argument("--collapse-untouched", action="store_true")
    p_cmp.add_argument("--solver", type=str, default=bench.RUST_SOLVER_NAME)
    p_cmp.add_argument("--json-out", type=Path, default=None)

    p_s3 = sub.add_parser(
        "stage3",
        help="Medium/long-horizon Modal paired A/B gate (default: curated stage3_36 at 60s; --panel all for 240).",
    )
    p_s3.add_argument(
        "--panel",
        choices=["stage3_36", "dev24", "smoke", "all"],
        default="stage3_36",
        help="Instance panel (default stage3_36 keeps Modal cost ~$0.12 at 60s; use 'all' for 240-model milestones).",
    )
    p_s3.add_argument("--time-limit", type=float, default=60.0)
    p_s3.add_argument("--seed", type=int, default=42)
    p_s3.add_argument("--base-build-key", type=str, default="")
    p_s3.add_argument("--run-id", type=str, default="")
    p_s3.add_argument("--download-dir", type=Path, default=bench.BENCH_DIR / "results" / "latest")
    p_s3.add_argument("--modal-bin", type=str, default=str(bench.ROOT / ".venv" / "bin" / "modal"))
    p_s3.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Offline mode: evaluate an already-downloaded Modal `--mode ab` CSV without running Modal.",
    )
    p_s3.add_argument("--json-out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "stratify":
        return run_stratify(args)
    if args.cmd == "stage0":
        return run_stage0(args)
    if args.cmd == "stage1":
        return run_stage1(args)
    if args.cmd == "stage2":
        return run_stage2(args)
    if args.cmd == "stage3":
        return run_stage3(args)
    if args.cmd == "anchor":
        return run_anchor(args)
    if args.cmd == "compare":
        return run_compare(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
