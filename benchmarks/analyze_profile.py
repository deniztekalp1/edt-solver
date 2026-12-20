#!/usr/bin/env python3
"""Deep benchmark and telemetry profiler for downloaded `edt-solver` Modal/local runs.

Reads `<run_id>.csv`, `<run_id>.meta.json`, and all raw `edt-solver` `.json` and
`.trace.jsonl` files under `<run_id>_artifacts/edt-solver/`, then emits:
  - `<run_id>_report.md` (human-readable engineering report)
  - `<run_id>_profile_summary.json` (structured summary for downstream scripts)

Usage:
  python3 benchmarks/analyze_profile.py --csv benchmarks/results/latest/<run_id>.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench  # noqa: E402


def _is_solved(r: bench.RunResult) -> bool:
    return (
        r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")
        and r.check_ok
        and r.solu_ok
        and r.solchecker_ok is not False
    )


def _is_failed(r: bench.RunResult) -> bool:
    return (not r.check_ok) or (not r.solu_ok) or (r.solchecker_ok is False)


def _load_csv_results(csv_path: Path) -> list[bench.RunResult]:
    rows: list[bench.RunResult] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(bench.csv_row_to_result(raw))
    return rows


def _resolve_artifact_path(raw_path: str | None, *, base_dir: Path, fallback: Path) -> Path | None:
    if raw_path:
        p = Path(raw_path)
        if not p.is_absolute():
            cand = ROOT / p
            if cand.exists():
                return cand
            cand2 = base_dir / p
            if cand2.exists():
                return cand2
        elif p.exists():
            return p
    if fallback.exists():
        return fallback
    return None


def _read_trace_trajectory(
    trace_path: Path | None,
    *,
    time_limit: float = 300.0,
) -> dict[str, Any]:
    tail_window_s = min(60.0, max(5.0, 0.25 * float(time_limit)))
    out: dict[str, Any] = {
        "events": 0,
        "last_phase": None,
        "last_time_s": None,
        "last_nodes": None,
        "last_lp_iters": None,
        "first_incumbent_s": None,
        "first_incumbent_source": None,
        "incumbent_sources": {},
        "gap_at_5s": None,
        "gap_at_10s": None,
        "gap_at_20s": None,
        "gap_at_30s": None,
        "gap_at_60s": None,
        "gap_at_120s": None,
        "gap_at_240s": None,
        "gap_final": None,
        "tail_window_s": tail_window_s,
        "still_improving_tail": None,
        "still_improving_last_60s": None,
    }
    if trace_path is None or not trace_path.exists():
        return out

    samples: list[tuple[float, float | None, float | None]] = []
    inc_sources: Counter[str] = Counter()
    cur_p: float | None = None
    cur_d: float | None = None
    opener = gzip.open if trace_path.suffix == ".gz" else open
    try:
        with opener(trace_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                out["events"] += 1
                t = ev.get("time_s")
                if t is None:
                    t = ev.get("elapsed_s")
                t_val = float(t) if isinstance(t, (int, float)) and math.isfinite(float(t)) else None
                if t_val is not None:
                    out["last_time_s"] = t_val
                phase = ev.get("phase") or ev.get("event") or ev.get("kind")
                if isinstance(phase, str):
                    out["last_phase"] = phase
                if isinstance(ev.get("nodes"), int):
                    out["last_nodes"] = ev["nodes"]
                if isinstance(ev.get("lp_iters"), int):
                    out["last_lp_iters"] = ev["lp_iters"]

                primal = ev.get("primal_bound")
                if primal is None:
                    primal = ev.get("primal")
                if primal is None:
                    primal = ev.get("incumbent")
                dual = ev.get("dual_bound")
                if dual is None:
                    dual = ev.get("dual")
                p_val = float(primal) if isinstance(primal, (int, float)) and math.isfinite(float(primal)) else None
                d_val = float(dual) if isinstance(dual, (int, float)) and math.isfinite(float(dual)) else None
                if p_val is not None:
                    cur_p = p_val
                if d_val is not None:
                    cur_d = d_val
                if phase == "incumbent":
                    src = ev.get("source")
                    src_name = str(src) if isinstance(src, str) and src.strip() else "unknown"
                    inc_sources[src_name] += 1
                    if out["first_incumbent_source"] is None:
                        out["first_incumbent_source"] = src_name
                if p_val is not None and out["first_incumbent_s"] is None and t_val is not None:
                    out["first_incumbent_s"] = t_val
                if t_val is not None and (cur_p is not None or cur_d is not None):
                    samples.append((t_val, cur_p, cur_d))
    except OSError:
        return out

    out["incumbent_sources"] = dict(inc_sources)

    def _gap_pct(p: float | None, d: float | None) -> float | None:
        if p is None or d is None:
            return None
        return abs(p - d) / max(abs(p), abs(d), 1e-10) * 100.0

    def _gap_at(horizon: float) -> float | None:
        val = None
        for ts, p, d in samples:
            if ts <= horizon + 1e-6:
                g = _gap_pct(p, d)
                if g is not None:
                    val = g
        return val

    def _improved_over_window(window_s: float) -> bool | None:
        if not samples:
            return None
        last_t, last_p, last_d = samples[-1]
        if last_t < 1.5 * window_s:
            return None
        earlier_t = last_t - window_s
        earlier_sample = None
        for ts, p, d in samples:
            if ts <= earlier_t:
                earlier_sample = (p, d)
        if earlier_sample is None:
            return None
        ep, ed = earlier_sample
        g_early = _gap_pct(ep, ed)
        g_end = _gap_pct(last_p, last_d)
        if g_early is not None and g_end is not None:
            return (g_early - g_end) > 0.1
        if ep is None and last_p is not None:
            return True
        if ed is not None and last_d is not None:
            return abs(last_d - ed) > 1e-4 * max(1.0, abs(ed))
        return False

    if samples:
        out["gap_at_5s"] = _gap_at(5.0)
        out["gap_at_10s"] = _gap_at(10.0)
        out["gap_at_20s"] = _gap_at(20.0)
        out["gap_at_30s"] = _gap_at(30.0)
        out["gap_at_60s"] = _gap_at(60.0)
        out["gap_at_120s"] = _gap_at(120.0)
        out["gap_at_240s"] = _gap_at(240.0)
        last_t, last_p, last_d = samples[-1]
        out["gap_final"] = _gap_pct(last_p, last_d)
        out["still_improving_tail"] = _improved_over_window(tail_window_s)
        out["still_improving_last_60s"] = _improved_over_window(60.0)

    return out


def classify_unsolved_bottleneck(
    r: bench.RunResult,
    raw_json: dict[str, Any] | None,
    trace_info: dict[str, Any],
    peer_rows: dict[str, bench.RunResult],
    solu_entry: bench.SoluEntry | None = None,
) -> str:
    if r.status == "KILLED":
        return "oom_or_sigkill"
    if r.status == "ITERATION_LIMIT":
        return "iteration_limit_abort"
    if r.status in ("NODE_LIMIT", "WORK_LIMIT"):
        return f"{r.status.lower()}_abort"
    if r.status == "TIMEOUT":
        phase = str(trace_info.get("last_phase") or "").lower()
        if "presolve" in phase:
            return "watchdog_in_presolve"
        if "root" in phase or "lp" in phase:
            return "watchdog_in_root_lp"
        return "watchdog_timeout"
    if r.status in ("ERROR", "UNKNOWN"):
        return "solver_error_or_unknown"
    if solu_entry is not None and solu_entry.kind == "inf":
        return "infeasible_unproven"

    total = max(r.wall_time_s, 1e-6)
    parse_s = r.parse_s or 0.0
    presolve_s = r.presolve_s or 0.0
    root_lp_s = r.root_lp_s or 0.0
    cuts_s = r.cuts_s or 0.0
    heur_s = r.heuristics_s or 0.0
    search_s = r.search_s or 0.0
    nodes = r.nodes or 0

    if parse_s / total >= 0.50:
        return "parse_bound"
    if presolve_s / total >= 0.50:
        return "presolve_bound"
    if root_lp_s / total >= 0.50 or (nodes == 0 and root_lp_s >= max(cuts_s, heur_s, search_s) and root_lp_s / total >= 0.30):
        return "root_lp_bound"
    if cuts_s / total >= 0.45:
        return "root_cuts_bound"
    if heur_s / total >= 0.45:
        return "heuristics_bound"

    tel = (raw_json or {}).get("telemetry") or {}
    prof = tel.get("profiler") or {}
    sb_s = float((prof.get("strong_branching") or {}).get("time_s", 0.0))
    if sb_s / total >= 0.35:
        return "strong_branching_bound"

    if r.primal is None:
        return "no_incumbent_in_search"

    if nodes > 0 and search_s > 10.0:
        nodes_per_s = nodes / search_s
        if nodes_per_s < 1.0:
            return "slow_node_lp"

    highs_r = peer_rows.get("highs")
    if (
        highs_r is not None
        and highs_r.root_bound_after_cuts is not None
        and r.root_bound_after_cuts is not None
    ):
        denom = max(abs(highs_r.root_bound_after_cuts), 1.0)
        sense = bench.normalize_obj_sense(r.sense or highs_r.sense)
        signed_lag = (
            (highs_r.root_bound_after_cuts - r.root_bound_after_cuts) / denom
            if sense == "min"
            else (r.root_bound_after_cuts - highs_r.root_bound_after_cuts) / denom
        )
        if signed_lag > 0.05:
            return "weak_root_dual_bound"

    if trace_info.get("still_improving_last_60s") is True:
        return "tree_search_progressing"
    if trace_info.get("still_improving_last_60s") is False:
        return "tree_search_stalled"
    return "tree_search_unclassified"


def classify_reference_state(
    r: bench.RunResult,
    solu_entry: bench.SoluEntry | None,
) -> str:
    if solu_entry is None:
        return "unknown_ref"
    if solu_entry.kind == "inf":
        return "infeasible_unproven"
    if solu_entry.kind != "opt" or solu_entry.value is None:
        return "unknown_ref"
    opt = solu_entry.value
    tol = 1e-6 * max(1.0, abs(opt))
    sense = bench.normalize_obj_sense(r.sense)
    primal_at_opt = r.primal is not None and (
        (r.primal <= opt + tol) if sense == "min" else (r.primal >= opt - tol)
    )
    dual_at_opt = r.dual is not None and (
        (r.dual >= opt - tol) if sense == "min" else (r.dual <= opt + tol)
    )
    if primal_at_opt and not dual_at_opt:
        return "found_opt_need_dual"
    if dual_at_opt and not primal_at_opt:
        return "dual_at_opt_need_primal"
    if primal_at_opt and dual_at_opt:
        return "both_at_opt_unclosed"
    return "both_deficient"


def _root_gap_closed_frac(
    r: bench.RunResult,
    solu_entry: bench.SoluEntry | None,
) -> float | None:
    if solu_entry is None or solu_entry.kind != "opt" or solu_entry.value is None:
        return None
    if r.root_lp_bound is None or r.root_bound_after_cuts is None:
        return None
    opt = solu_entry.value
    sense = bench.normalize_obj_sense(r.sense)
    sign = 1.0 if sense == "min" else -1.0
    lp_val = sign * r.root_lp_bound
    after_val = sign * r.root_bound_after_cuts
    opt_val = sign * opt
    denom = opt_val - lp_val
    if denom <= 1e-6 * max(1.0, abs(opt_val)):
        return None
    closed = (after_val - lp_val) / denom
    return max(0.0, min(1.0, closed))


def _load_strata_map() -> dict[str, str]:
    order_path = BENCH_DIR / "studies" / "tier2_stratified_order.json"
    if not order_path.exists():
        return {}
    try:
        data = json.loads(order_path.read_text(encoding="utf-8"))
        meta = data.get("instance_metadata") or {}
        out: dict[str, str] = {}
        for inst, info in meta.items():
            if isinstance(info, dict) and isinstance(info.get("stratum"), str):
                out[inst] = info["stratum"]
        return out
    except (OSError, json.JSONDecodeError):
        return {}


def _dominant_row_class(popso_json: dict[str, Any] | None) -> str | None:
    if not isinstance(popso_json, dict):
        return None
    model = popso_json.get("model")
    if not isinstance(model, dict):
        return None
    rc = model.get("row_classes")
    if not isinstance(rc, dict):
        return None
    best_cls = None
    best_cnt = 0
    for k, v in rc.items():
        if k in ("empty", "free", "singleton"):
            continue
        cnt = int(v or 0)
        if cnt > best_cnt:
            best_cnt = cnt
            best_cls = str(k)
    return best_cls


def analyze_run(csv_path: Path, artifacts_dir: Path | None = None) -> dict[str, Any]:
    results = _load_csv_results(csv_path)
    solu_map = bench.parse_solu(bench.SOLU_FILE)
    strata_map = _load_strata_map()
    meta_path = bench.meta_path_for_csv(csv_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    time_limit = float(meta.get("time_limit_s") or max((r.wall_time_s for r in results), default=300.0))

    if artifacts_dir is None:
        candidate = csv_path.with_name(csv_path.stem + "_artifacts")
        if candidate.exists():
            artifacts_dir = candidate

    solvers = sorted({r.solver for r in results}, key=lambda s: (0 if s == "edt-solver" else 1, s))
    peer_solvers = [s for s in solvers if s != "edt-solver"]
    by_solver: dict[str, list[bench.RunResult]] = defaultdict(list)
    by_inst: dict[str, dict[str, bench.RunResult]] = defaultdict(dict)
    for r in results:
        by_solver[r.solver].append(r)
        by_inst[r.instance][r.solver] = r

    common_solved_insts = {
        inst
        for inst, smap in by_inst.items()
        if len(smap) == len(solvers) and all(_is_solved(smap[s]) for s in solvers)
    }

    solver_metrics: dict[str, dict[str, Any]] = {}
    for solver in solvers:
        rows = by_solver[solver]
        solved = [r for r in rows if _is_solved(r)]
        failed = [r for r in rows if _is_failed(r)]
        unsolved = [r for r in rows if not _is_solved(r)]
        unsolved_gaps = [r.gap_pct for r in unsolved if r.gap_pct is not None and math.isfinite(r.gap_pct)]
        times = [min(r.wall_time_s, time_limit) if _is_solved(r) else time_limit for r in rows]
        common_times = [min(r.wall_time_s, time_limit) for r in rows if r.instance in common_solved_insts]
        pdis = [r.primal_dual_integral for r in rows if r.primal_dual_integral is not None and math.isfinite(r.primal_dual_integral)]
        rss_vals = [r.peak_rss_mb for r in rows if r.peak_rss_mb is not None and math.isfinite(r.peak_rss_mb)]
        feasible = [r for r in rows if r.primal is not None or r.status == "INFEASIBLE"]
        status_counts = dict(Counter(r.status for r in rows))
        solver_metrics[solver] = {
            "version": (meta.get("solver_versions") or {}).get(solver, "?"),
            "total": len(rows),
            "solved": len(solved),
            "failures": len(failed),
            "feasible": len(feasible),
            "sgm_time_s": bench.shifted_geom_mean(times, shift=10.0) if times else None,
            "sgm1_time_s": bench.shifted_geom_mean(times, shift=1.0) if times else None,
            "common_solved_count": len(common_solved_insts),
            "common_sgm_time_s": bench.shifted_geom_mean(common_times, shift=10.0) if common_times else None,
            "common_sgm1_time_s": bench.shifted_geom_mean(common_times, shift=1.0) if common_times else None,
            "mean_unsolved_gap_pct": statistics.mean(unsolved_gaps) if unsolved_gaps else None,
            "median_unsolved_gap_pct": statistics.median(unsolved_gaps) if unsolved_gaps else None,
            "unsolved_total": len(unsolved),
            "unsolved_with_gap": len(unsolved_gaps),
            "mean_pdi": statistics.mean(pdis) if pdis else None,
            "median_rss_mb": statistics.median(rss_vals) if rss_vals else None,
            "max_rss_mb": max(rss_vals) if rss_vals else None,
            "cpu_starved": sum(1 for r in rows if r.cpu_starved),
            "status_counts": status_counts,
        }

    edt_solved_set = {r.instance for r in by_solver.get("edt-solver", []) if _is_solved(r)}
    highs_solved_set = {r.instance for r in by_solver.get("highs", []) if _is_solved(r)}
    scip_solved_set = {r.instance for r in by_solver.get("scip", []) if _is_solved(r)}
    popso_solved_set = {r.instance for r in by_solver.get("popso", []) if _is_solved(r)}
    peer_solved_sets = {
        s: {r.instance for r in by_solver.get(s, []) if _is_solved(r)}
        for s in peer_solvers
    }
    all_peers_union: set[str] = set().union(*peer_solved_sets.values()) if peer_solved_sets else set()
    overlap = {
        "edt_solved": len(edt_solved_set),
        "highs_solved": len(highs_solved_set),
        "scip_solved": len(scip_solved_set),
        "popso_solved": len(popso_solved_set),
        "peer_solved": {s: len(pset) for s, pset in peer_solved_sets.items()},
        "peer_only_vs_edt": {s: len(pset - edt_solved_set) for s, pset in peer_solved_sets.items()},
        "edt_only_vs_peer": {s: len(edt_solved_set - pset) for s, pset in peer_solved_sets.items()},
        "highs_only_vs_edt": len(highs_solved_set - edt_solved_set),
        "scip_only_vs_edt": len(scip_solved_set - edt_solved_set),
        "popso_only_vs_edt": len(popso_solved_set - edt_solved_set),
        "either_rival_not_edt": len(all_peers_union - edt_solved_set),
        "edt_not_highs": len(edt_solved_set - highs_solved_set),
        "edt_not_scip": len(edt_solved_set - scip_solved_set),
        "edt_not_popso": len(edt_solved_set - popso_solved_set),
        "edt_unique": len(edt_solved_set - all_peers_union),
    }

    horizons = [1.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 180.0, 300.0]
    horizon_curve: dict[str, dict[str, int]] = {}
    for solver in solvers:
        horizon_curve[solver] = {
            f"{int(h)}s": sum(
                1 for r in by_solver[solver] if _is_solved(r) and r.wall_time_s <= h
            )
            for h in horizons
            if h <= time_limit + 1e-6
        }

    comp_time: dict[str, float] = defaultdict(float)
    comp_work: dict[str, int] = defaultdict(int)
    comp_calls: dict[str, int] = defaultdict(int)
    comp_dominant_count: Counter[str] = Counter()

    cut_agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {"generated": 0.0, "applied": 0.0, "time_s": 0.0, "bound_gain": 0.0, "instances_applied": 0.0}
    )
    cut_pool_agg: dict[str, float] = defaultdict(float)
    lp_epochs_agg: dict[str, float] = defaultdict(float)
    heur_agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0.0, "feasible": 0.0, "improved": 0.0, "time_s": 0.0}
    )
    presolve_agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "calls": 0.0,
            "bounds_tightened": 0.0,
            "coeffs_tightened": 0.0,
            "vars_substituted": 0.0,
            "rows_removed": 0.0,
            "nnz_delta": 0.0,
            "time_s": 0.0,
        }
    )
    lp_agg: dict[str, float] = defaultdict(float)
    search_agg: dict[str, float] = defaultdict(float)
    root_cut_stop_reasons: Counter[str] = Counter()
    edt_inc_sources_all: Counter[str] = Counter()
    edt_inc_sources_first: Counter[str] = Counter()

    bottlenecks: Counter[str] = Counter()
    bottlenecks_rival_solved: Counter[str] = Counter()
    bottleneck_examples: dict[str, list[str]] = defaultdict(list)
    ref_decomp_all: Counter[str] = Counter()
    ref_decomp_rival_solved: Counter[str] = Counter()
    ref_decomp_examples: dict[str, list[str]] = defaultdict(list)

    trace_improving_yes = 0
    trace_improving_no = 0
    trace_unclassified = 0
    tail_window_s = min(60.0, max(5.0, 0.25 * float(time_limit)))
    raw_json_loaded = 0
    raw_trace_loaded = 0
    high_impact_gaps: list[dict[str, Any]] = []
    failure_details: list[dict[str, Any]] = []

    popso_jsons: dict[str, dict[str, Any]] = {}
    for r in by_solver.get("popso", []):
        fallback_pjson = (
            (artifacts_dir / "popso" / f"{r.instance}.json")
            if artifacts_dir is not None
            else Path("/nonexistent")
        )
        pjson_p = _resolve_artifact_path(r.raw_json_path, base_dir=csv_path.parent, fallback=fallback_pjson)
        if pjson_p is not None:
            try:
                obj = json.loads(pjson_p.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    popso_jsons[r.instance] = obj
            except (OSError, json.JSONDecodeError):
                pass

    for r in results:
        if _is_failed(r):
            failure_details.append(
                {
                    "instance": r.instance,
                    "solver": r.solver,
                    "status": r.status,
                    "primal": r.primal,
                    "dual": r.dual,
                    "check_ok": r.check_ok,
                    "solchecker_ok": r.solchecker_ok,
                    "solu_ok": r.solu_ok,
                    "errors": r.errors,
                }
            )

    for r in by_solver.get("edt-solver", []):
        fallback_json = (
            (artifacts_dir / "edt-solver" / f"{r.instance}.json")
            if artifacts_dir is not None
            else Path("/nonexistent")
        )
        fallback_trace_gz = (
            (artifacts_dir / "edt-solver" / f"{r.instance}.trace.jsonl.gz")
            if artifacts_dir is not None
            else Path("/nonexistent")
        )
        fallback_trace = (
            (artifacts_dir / "edt-solver" / f"{r.instance}.trace.jsonl")
            if artifacts_dir is not None
            else Path("/nonexistent")
        )
        json_p = _resolve_artifact_path(r.raw_json_path, base_dir=csv_path.parent, fallback=fallback_json)
        trace_p = _resolve_artifact_path(
            r.raw_trace_path,
            base_dir=csv_path.parent,
            fallback=fallback_trace_gz if fallback_trace_gz.exists() else fallback_trace,
        )

        raw_json: dict[str, Any] | None = None
        if json_p is not None:
            try:
                raw_json = json.loads(json_p.read_text(encoding="utf-8"))
                raw_json_loaded += 1
            except (OSError, json.JSONDecodeError):
                raw_json = None

        trace_info = _read_trace_trajectory(trace_p, time_limit=time_limit)
        if trace_info["events"] > 0:
            raw_trace_loaded += 1
        for src, cnt in (trace_info.get("incumbent_sources") or {}).items():
            edt_inc_sources_all[src] += int(cnt)
        if trace_info.get("first_incumbent_source"):
            edt_inc_sources_first[str(trace_info["first_incumbent_source"])] += 1

        if raw_json is not None:
            tel = raw_json.get("telemetry") or {}
            prof = tel.get("profiler") or {}
            top_comp = None
            top_comp_t = 0.0
            for cname, entry in prof.items():
                if not isinstance(entry, dict):
                    continue
                t_s = float(entry.get("time_s") or 0.0)
                w_u = int(entry.get("work_units") or 0)
                c_n = int(entry.get("calls") or 0)
                comp_time[cname] += t_s
                comp_work[cname] += w_u
                comp_calls[cname] += c_n
                if t_s > top_comp_t:
                    top_comp_t = t_s
                    top_comp = cname
            if top_comp is not None and r.wall_time_s >= 5.0 and top_comp_t >= 0.40 * r.wall_time_s:
                comp_dominant_count[top_comp] += 1

            for fam, entry in (tel.get("cuts_by_family") or {}).items():
                if not isinstance(entry, dict):
                    continue
                cut_agg[fam]["generated"] += float(entry.get("generated") or 0)
                applied = float(entry.get("applied") or 0)
                cut_agg[fam]["applied"] += applied
                cut_agg[fam]["time_s"] += float(entry.get("time_s") or 0.0)
                cut_agg[fam]["bound_gain"] += float(entry.get("bound_gain") or 0.0)
                if applied > 0:
                    cut_agg[fam]["instances_applied"] += 1

            for hname, entry in (tel.get("heuristics") or {}).items():
                if not isinstance(entry, dict):
                    continue
                heur_agg[hname]["calls"] += float(entry.get("calls") or 0)
                heur_agg[hname]["feasible"] += float(entry.get("feasible") or 0)
                heur_agg[hname]["improved"] += float(entry.get("improved") or 0)
                heur_agg[hname]["time_s"] += float(entry.get("time_s") or 0.0)

            for pname, entry in (tel.get("presolve_passes") or {}).items():
                if not isinstance(entry, dict):
                    continue
                presolve_agg[pname]["calls"] += float(entry.get("calls") or 0)
                presolve_agg[pname]["bounds_tightened"] += float(entry.get("bounds_tightened") or 0)
                presolve_agg[pname]["coeffs_tightened"] += float(entry.get("coeffs_tightened") or 0)
                presolve_agg[pname]["vars_substituted"] += float(entry.get("vars_substituted") or 0)
                presolve_agg[pname]["rows_removed"] += float(entry.get("rows_removed") or 0)
                presolve_agg[pname]["nnz_delta"] += float(entry.get("nnz_delta") or 0)
                presolve_agg[pname]["time_s"] += float(entry.get("time_s") or 0.0)

            cp = tel.get("cut_pool") or {}
            for key in ("pool_inserted", "pool_reentered", "pool_evicted", "lp_retired_to_pool"):
                cut_pool_agg[key] += float(cp.get(key) or 0.0)
            cut_pool_agg["pool_peak_nnz_max"] = max(
                cut_pool_agg["pool_peak_nnz_max"], float(cp.get("pool_peak_nnz") or 0.0)
            )

            ep = tel.get("lp_epochs") or {}
            for key in (
                "epoch_transitions",
                "basis_remap_success",
                "basis_remap_fallback",
                "post_remap_lp_iters",
                "post_remap_refactors",
                "lp_epoch_rebuild_s",
                "lp_epoch_rebuild_work",
                "tree_lp_cuts_purged",
                "tree_pool_scans",
                "tree_cuts_from_pool",
                "tree_fresh_scans",
                "tree_cuts_fresh",
                "tree_sep_merge_s",
                "tree_sep_merge_work",
            ):
                lp_epochs_agg[key] += float(ep.get(key) or 0.0)

            lp = tel.get("lp") or {}
            for key in (
                "solves",
                "warm_starts",
                "refactorizations",
                "refactor_basis_change",
                "refactor_update_limit",
                "refactor_numerical",
                "refactor_certificate",
                "singular_rebuilds",
                "degenerate_pivots",
                "bound_flips",
                "ftran_time_s",
                "flip_ftran_time_s",
                "btran_time_s",
                "pricing_time_s",
                "factor_time_s",
                "factor_basis_change_s",
                "factor_update_limit_s",
                "factor_numerical_s",
                "factor_certificate_s",
                "solve_time_s",
                "safe_dual_calls",
                "safe_dual_time_s",
                "safe_dual_work",
                "safe_dual_fast_cols",
                "safe_dual_exact_cols",
                "safe_dual_recover_calls",
                "safe_dual_refactor_calls",
                "pricing_dense_pivots",
                "pricing_sparse_pivots",
            ):
                lp_agg[key] += float(lp.get(key) or 0.0)

            st = tel.get("search") or {}
            for key in (
                "root_cut_rounds",
                "root_restarts",
                "tree_restarts",
                "strong_branch_calls",
                "strong_branch_lp_iters",
                "strong_branch_time_s",
                "nodes_pruned_bound",
                "nodes_pruned_infeasible",
                "nodes_integral",
                "numerical_errors",
                "numerical_recoveries",
                "unresolved_nodes_fathomed",
                "unresolved_nodes_remaining",
            ):
                search_agg[key] += float(st.get(key) or 0.0)
            stop_reason = st.get("root_cut_stop_reason")
            if isinstance(stop_reason, str) and stop_reason:
                root_cut_stop_reasons[stop_reason] += 1

        if not _is_solved(r):
            peers = by_inst[r.instance]
            solu_entry = solu_map.get(r.instance)
            cat = classify_unsolved_bottleneck(r, raw_json, trace_info, peers, solu_entry=solu_entry)
            bottlenecks[cat] += 1
            ref_state = classify_reference_state(r, solu_entry)
            ref_decomp_all[ref_state] += 1
            rival_solved = any(
                _is_solved(peers[s]) for s in peer_solvers if s in peers
            )
            if rival_solved:
                bottlenecks_rival_solved[cat] += 1
                ref_decomp_rival_solved[ref_state] += 1
                if len(ref_decomp_examples[ref_state]) < 10:
                    ref_decomp_examples[ref_state].append(r.instance)
            if len(bottleneck_examples[cat]) < 8:
                bottleneck_examples[cat].append(r.instance)

            tail_imp = trace_info["still_improving_tail"]
            if tail_imp is True:
                trace_improving_yes += 1
            elif tail_imp is False:
                trace_improving_no += 1
            else:
                trace_unclassified += 1

            if rival_solved:
                best_rival_t = min(
                    peers[s].wall_time_s
                    for s in peer_solvers
                    if s in peers and _is_solved(peers[s])
                )
                per_peer_s = {
                    s: (round(peers[s].wall_time_s, 2) if s in peers and _is_solved(peers[s]) else None)
                    for s in peer_solvers
                }
                high_impact_gaps.append(
                    {
                        "instance": r.instance,
                        "best_rival_s": round(best_rival_t, 2),
                        "per_peer_s": per_peer_s,
                        "highs_s": per_peer_s.get("highs"),
                        "scip_s": per_peer_s.get("scip"),
                        "popso_s": per_peer_s.get("popso"),
                        "edt_status": r.status,
                        "edt_gap_pct": round(r.gap_pct, 2) if r.gap_pct is not None else None,
                        "edt_nodes": r.nodes,
                        "edt_lp_iters": r.lp_iters,
                        "bottleneck": cat,
                        "phases_s": {
                            "presolve": round(r.presolve_s or 0.0, 1),
                            "root_lp": round(r.root_lp_s or 0.0, 1),
                            "cuts": round(r.cuts_s or 0.0, 1),
                            "heur": round(r.heuristics_s or 0.0, 1),
                            "search": round(r.search_s or 0.0, 1),
                        },
                        "peak_rss_mb": round(r.peak_rss_mb, 1) if r.peak_rss_mb is not None else None,
                    }
                )

    high_impact_gaps.sort(key=lambda x: x["best_rival_s"])

    total_comp_time = sum(comp_time.values()) or 1e-9
    profiler_rows = [
        {
            "component": cname,
            "time_s": round(comp_time[cname], 2),
            "time_pct": round(comp_time[cname] / total_comp_time * 100.0, 2),
            "work_units": comp_work[cname],
            "calls": comp_calls[cname],
            "dominant_instances": comp_dominant_count[cname],
        }
        for cname in sorted(comp_time, key=lambda c: comp_time[c], reverse=True)
    ]

    peer_comparisons: dict[str, dict[str, Any]] = {}
    for peer in peer_solvers:
        paired = [
            (smap["edt-solver"], smap[peer])
            for smap in by_inst.values()
            if "edt-solver" in smap and peer in smap
        ]
        if not paired:
            continue
        both_solved = [(e, p) for e, p in paired if _is_solved(e) and _is_solved(p)]
        speed_ratios = [
            max(e.wall_time_s, 1e-3) / max(p.wall_time_s, 1e-3)
            for e, p in both_solved
        ]
        node_ratios = [
            max(e.nodes or 0, 1) / max(p.nodes or 0, 1)
            for e, p in both_solved
            if e.nodes is not None and p.nodes is not None
        ]
        edt_pre_ratios = [
            e.presolved_nnz / e.orig_nnz
            for e, p in paired
            if e.orig_nnz and e.presolved_nnz is not None and p.orig_nnz and p.presolved_nnz is not None
        ]
        peer_pre_ratios = [
            p.presolved_nnz / p.orig_nnz
            for e, p in paired
            if e.orig_nnz and e.presolved_nnz is not None and p.orig_nnz and p.presolved_nnz is not None
        ]
        peer_presolve_wins: list[dict[str, Any]] = []
        for e, p in paired:
            if e.orig_nnz and e.presolved_nnz is not None and p.orig_nnz and p.presolved_nnz is not None:
                er = e.presolved_nnz / e.orig_nnz
                pr = p.presolved_nnz / p.orig_nnz
                if er - pr >= 0.20:
                    peer_presolve_wins.append(
                        {"instance": e.instance, "edt_kept_pct": round(er * 100.0, 1), "peer_kept_pct": round(pr * 100.0, 1)}
                    )
        peer_presolve_wins.sort(key=lambda x: -(x["edt_kept_pct"] - x["peer_kept_pct"]))

        edt_root_closed: list[float] = []
        peer_root_closed: list[float] = []
        peer_root_wins: list[dict[str, Any]] = []
        for e, p in paired:
            se = solu_map.get(e.instance)
            eg = _root_gap_closed_frac(e, se)
            pg = _root_gap_closed_frac(p, se)
            if eg is not None and pg is not None:
                edt_root_closed.append(eg)
                peer_root_closed.append(pg)
                if pg - eg >= 0.25:
                    peer_root_wins.append(
                        {"instance": e.instance, "edt_closed_pct": round(eg * 100.0, 1), "peer_closed_pct": round(pg * 100.0, 1)}
                    )
        peer_root_wins.sort(key=lambda x: -(x["peer_closed_pct"] - x["edt_closed_pct"]))

        edt_ttff = [
            e.time_to_first_feasible_s
            for e, p in paired
            if e.time_to_first_feasible_s is not None and p.time_to_first_feasible_s is not None
        ]
        peer_ttff = [
            p.time_to_first_feasible_s
            for e, p in paired
            if e.time_to_first_feasible_s is not None and p.time_to_first_feasible_s is not None
        ]

        comp_entry: dict[str, Any] = {
            "paired_instances": len(paired),
            "common_solved": len(both_solved),
            "edt_faster_on_common": sum(1 for e, p in both_solved if e.wall_time_s < p.wall_time_s),
            "peer_faster_on_common": sum(1 for e, p in both_solved if p.wall_time_s < e.wall_time_s),
            "median_time_ratio_edt_over_peer": round(statistics.median(speed_ratios), 3) if speed_ratios else None,
            "median_node_ratio_edt_over_peer": round(statistics.median(node_ratios), 3) if node_ratios else None,
            "presolve_paired": len(edt_pre_ratios),
            "edt_median_nnz_kept_pct": round(statistics.median(edt_pre_ratios) * 100.0, 1) if edt_pre_ratios else None,
            "peer_median_nnz_kept_pct": round(statistics.median(peer_pre_ratios) * 100.0, 1) if peer_pre_ratios else None,
            "peer_presolve_gt20pp_wins": len(peer_presolve_wins),
            "peer_presolve_top_wins": peer_presolve_wins[:10],
            "root_gap_paired": len(edt_root_closed),
            "edt_median_root_gap_closed_pct": round(statistics.median(edt_root_closed) * 100.0, 1) if edt_root_closed else None,
            "peer_median_root_gap_closed_pct": round(statistics.median(peer_root_closed) * 100.0, 1) if peer_root_closed else None,
            "edt_root_zero_closed": sum(1 for x in edt_root_closed if x <= 1e-6),
            "peer_root_zero_closed": sum(1 for x in peer_root_closed if x <= 1e-6),
            "peer_root_gt25pp_wins": len(peer_root_wins),
            "peer_root_top_wins": peer_root_wins[:10],
            "ttff_paired": len(edt_ttff),
            "edt_median_ttff_s": round(statistics.median(edt_ttff), 3) if edt_ttff else None,
            "peer_median_ttff_s": round(statistics.median(peer_ttff), 3) if peer_ttff else None,
            "edt_only_feasible": sum(1 for e, p in paired if (e.primal is not None) and (p.primal is None) and p.status != "INFEASIBLE"),
            "peer_only_feasible": sum(1 for e, p in paired if (p.primal is not None) and (e.primal is None) and e.status != "INFEASIBLE"),
        }
        if peer == "popso" and popso_jsons:
            popso_inc_all: Counter[str] = Counter()
            popso_inc_first: Counter[str] = Counter()
            barrier_insts: list[str] = []
            barrier_popso_solved = 0
            barrier_edt_solved = 0
            restart_insts = 0
            for e, p in paired:
                pj = popso_jsons.get(e.instance)
                if not pj:
                    continue
                ri = pj.get("run") or {}
                incs = ri.get("incumbents") or []
                if isinstance(incs, list) and incs:
                    first_src = str(incs[0].get("source") or "unknown")
                    popso_inc_first[first_src] += 1
                    for inc in incs:
                        if isinstance(inc, dict):
                            popso_inc_all[str(inc.get("source") or "unknown")] += int(inc.get("count") or 1)
                if int(ri.get("barrier_iterations") or 0) > 0:
                    barrier_insts.append(e.instance)
                    if _is_solved(p):
                        barrier_popso_solved += 1
                    if _is_solved(e):
                        barrier_edt_solved += 1
                if int(ri.get("restarts") or 0) > 0 or int(ri.get("tree_restarts") or 0) > 0:
                    restart_insts += 1
            comp_entry["popso_profile_loaded"] = len(popso_jsons)
            comp_entry["popso_incumbent_first_sources"] = dict(popso_inc_first.most_common())
            comp_entry["popso_incumbent_all_sources"] = dict(popso_inc_all.most_common())
            comp_entry["popso_barrier_used_count"] = len(barrier_insts)
            comp_entry["popso_barrier_popso_solved"] = barrier_popso_solved
            comp_entry["popso_barrier_edt_solved"] = barrier_edt_solved
            comp_entry["popso_barrier_examples"] = barrier_insts[:10]
            comp_entry["popso_restarts_used_count"] = restart_insts
        peer_comparisons[peer] = comp_entry

    strata_breakdown: dict[str, dict[str, dict[str, Any]]] = {}
    if strata_map:
        by_stratum: dict[str, list[str]] = defaultdict(list)
        for inst in by_inst:
            st_name = strata_map.get(inst)
            if st_name:
                by_stratum[st_name].append(inst)
        for st_name, insts in sorted(by_stratum.items()):
            strata_breakdown[st_name] = {}
            for s in solvers:
                srows = [by_inst[i][s] for i in insts if s in by_inst[i]]
                ssolved = [r for r in srows if _is_solved(r)]
                stimes = [min(r.wall_time_s, time_limit) if _is_solved(r) else time_limit for r in srows]
                sgaps = [r.gap_pct for r in srows if (not _is_solved(r)) and r.gap_pct is not None and math.isfinite(r.gap_pct)]
                strata_breakdown[st_name][s] = {
                    "n": len(srows),
                    "solved": len(ssolved),
                    "feasible": sum(1 for r in srows if r.primal is not None or r.status == "INFEASIBLE"),
                    "sgm10_s": round(bench.shifted_geom_mean(stimes, shift=10.0), 2) if stimes else None,
                    "mean_unsolv_gap_pct": round(statistics.mean(sgaps), 2) if sgaps else None,
                }

    structure_breakdown: dict[str, dict[str, dict[str, Any]]] = {}
    if popso_jsons:
        by_struct: dict[str, list[str]] = defaultdict(list)
        for inst, pj in popso_jsons.items():
            cls = _dominant_row_class(pj) or "other"
            by_struct[cls].append(inst)
        for cls, insts in sorted(by_struct.items(), key=lambda kv: -len(kv[1])):
            structure_breakdown[cls] = {}
            for s in solvers:
                srows = [by_inst[i][s] for i in insts if s in by_inst[i]]
                ssolved = [r for r in srows if _is_solved(r)]
                stimes = [min(r.wall_time_s, time_limit) if _is_solved(r) else time_limit for r in srows]
                structure_breakdown[cls][s] = {
                    "n": len(srows),
                    "solved": len(ssolved),
                    "feasible": sum(1 for r in srows if r.primal is not None or r.status == "INFEASIBLE"),
                    "sgm10_s": round(bench.shifted_geom_mean(stimes, shift=10.0), 2) if stimes else None,
                }

    return {
        "csv_path": str(csv_path),
        "meta": meta,
        "time_limit_s": time_limit,
        "peer_solvers": peer_solvers,
        "solver_metrics": solver_metrics,
        "overlap": overlap,
        "horizon_curve": horizon_curve,
        "peer_comparisons": peer_comparisons,
        "strata_breakdown": strata_breakdown,
        "structure_breakdown": structure_breakdown,
        "raw_telemetry_coverage": {
            "edt_rows": len(by_solver.get("edt-solver", [])),
            "raw_json_loaded": raw_json_loaded,
            "raw_trace_loaded": raw_trace_loaded,
            "popso_json_loaded": len(popso_jsons),
            "tail_window_s": tail_window_s,
            "unsolved_still_improving_last_60s": trace_improving_yes,
            "unsolved_flatlined_last_60s": trace_improving_no,
            "unsolved_trace_unclassified": trace_unclassified,
        },
        "bottlenecks_all_unsolved": dict(bottlenecks.most_common()),
        "bottlenecks_rival_solved": dict(bottlenecks_rival_solved.most_common()),
        "bottleneck_examples": dict(bottleneck_examples),
        "reference_decomposition_all": dict(ref_decomp_all.most_common()),
        "reference_decomposition_rival_solved": dict(ref_decomp_rival_solved.most_common()),
        "reference_decomposition_examples": dict(ref_decomp_examples),
        "profiler_rollup": profiler_rows,
        "lp_telemetry": {k: round(v, 3) for k, v in sorted(lp_agg.items())},
        "search_telemetry": {k: round(v, 3) for k, v in sorted(search_agg.items())},
        "root_cut_stop_reasons": dict(root_cut_stop_reasons.most_common()),
        "cut_pool_telemetry": {k: round(v, 3) for k, v in sorted(cut_pool_agg.items())},
        "lp_epochs_telemetry": {k: round(v, 3) for k, v in sorted(lp_epochs_agg.items())},
        "edt_incumbent_first_sources": dict(edt_inc_sources_first.most_common()),
        "edt_incumbent_all_sources": dict(edt_inc_sources_all.most_common()),
        "cuts_by_family": {
            fam: {k: round(v, 3) for k, v in vals.items()}
            for fam, vals in sorted(cut_agg.items(), key=lambda kv: kv[1]["time_s"], reverse=True)
        },
        "heuristics": {
            name: {k: round(v, 3) for k, v in vals.items()}
            for name, vals in sorted(heur_agg.items(), key=lambda kv: kv[1]["time_s"], reverse=True)
        },
        "presolve_passes": {
            name: {k: round(v, 3) for k, v in vals.items()}
            for name, vals in sorted(presolve_agg.items(), key=lambda kv: kv[1]["time_s"], reverse=True)
        },
        "top_high_impact_gaps": high_impact_gaps[:30],
        "failures": failure_details,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = summary.get("meta") or {}
    run_id = meta.get("run_id") or Path(summary["csv_path"]).stem
    lines.append(f"# Deep benchmark and profile report: `{run_id}`")
    lines.append("")
    lines.append(
        f"- **Git SHA:** `{meta.get('git_sha', '?')}` | **Time limit:** `{summary['time_limit_s']:.0f}s` "
        f"| **Seed:** `{meta.get('seed', '?')}` | **Threads:** `{meta.get('threads', 1)}` "
        f"| **Memory request (soft):** `{meta.get('memory_mb', '?')} MiB`"
    )
    cov = summary["raw_telemetry_coverage"]
    lines.append(
        f"- **Raw telemetry downloaded:** `{cov['raw_json_loaded']}/{cov['edt_rows']}` solver JSON files, "
        f"`{cov['raw_trace_loaded']}/{cov['edt_rows']}` live JSONL traces"
        + (f", `{cov['popso_json_loaded']}` popso profile JSON files" if cov.get("popso_json_loaded") else "")
    )
    if meta.get("modal_cpu_models"):
        lines.append(f"- **Modal CPU models observed:** `{meta['modal_cpu_models']}`")
    lines.append("")

    lines.append("## Headline Mittelmann comparison")
    lines.append("")
    lines.append(
        "| Solver | Version | Run | Solved | Failures | Feasible | SGM10s (all) | SGM1s (all) | SGM10s (common) | "
        "Mean unsolv gap % | Median RSS (MiB) | Max RSS (MiB) | CPU starved |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for solver, m in summary["solver_metrics"].items():
        sgm_all = f"{m['sgm_time_s']:.2f}" if m["sgm_time_s"] is not None else "-"
        sgm1_all = f"{m['sgm1_time_s']:.2f}" if m.get("sgm1_time_s") is not None else "-"
        sgm_com = f"{m['common_sgm_time_s']:.2f}" if m["common_sgm_time_s"] is not None else "-"
        ugap = (
            f"{m['mean_unsolved_gap_pct']:.2f} ({m['unsolved_with_gap']}/{m['unsolved_total']})"
            if m["mean_unsolved_gap_pct"] is not None
            else "-"
        )
        med_rss = f"{m['median_rss_mb']:.0f}" if m["median_rss_mb"] is not None else "-"
        max_rss = f"{m['max_rss_mb']:.0f}" if m["max_rss_mb"] is not None else "-"
        lines.append(
            f"| `{solver}` | {m['version']} | {m['total']} | {m['solved']} | {m['failures']} | "
            f"{m['feasible']} | {sgm_all} | {sgm1_all} | {sgm_com} | {ugap} | {med_rss} | {max_rss} | {m['cpu_starved']} |"
        )
    lines.append("")

    ov = summary["overlap"]
    peers = summary.get("peer_solvers") or [s for s in summary["solver_metrics"] if s != "edt-solver"]
    peer_parts = [f"{p}-only vs edt: `{ov.get('peer_only_vs_edt', {}).get(p, 0)}`" for p in peers]
    peer_str = f" ({', '.join(peer_parts)})" if peer_parts else ""
    lines.append(
        f"Commonly solved by all solvers: `{next(iter(summary['solver_metrics'].values()))['common_solved_count']}`. "
        f"Solved by a peer but not `edt-solver`: `{ov['either_rival_not_edt']}`{peer_str}. "
        f"Solved by `edt-solver` only: `{ov['edt_unique']}`."
    )
    lines.append("")

    if summary.get("peer_comparisons"):
        lines.append("## Head-to-head stage comparison (`edt-solver` vs peers)")
        lines.append("")
        for peer, pc in summary["peer_comparisons"].items():
            lines.append(f"### `edt-solver` vs `{peer}` ({pc['paired_instances']} paired instances)")
            lines.append("")
            tr = f"{pc['median_time_ratio_edt_over_peer']:.2f}x" if pc["median_time_ratio_edt_over_peer"] is not None else "-"
            nr = f"{pc['median_node_ratio_edt_over_peer']:.2f}x" if pc["median_node_ratio_edt_over_peer"] is not None else "-"
            lines.append(
                f"- **Common solved (`{pc['common_solved']}`):** edt faster on `{pc['edt_faster_on_common']}`, "
                f"`{peer}` faster on `{pc['peer_faster_on_common']}`, median time ratio `edt/{peer}={tr}`, "
                f"median node ratio `edt/{peer}={nr}`."
            )
            if pc["presolve_paired"] > 0:
                lines.append(
                    f"- **Presolve (`{pc['presolve_paired']}` paired):** median NNZ kept `edt={pc['edt_median_nnz_kept_pct']}%` "
                    f"vs `{peer}={pc['peer_median_nnz_kept_pct']}%`; `{peer}` kept >=20pp less NNZ on `{pc['peer_presolve_gt20pp_wins']}` instances."
                )
            if pc["root_gap_paired"] > 0:
                lines.append(
                    f"- **Root cuts (`{pc['root_gap_paired']}` measurable):** median gap closed "
                    f"`edt={pc['edt_median_root_gap_closed_pct']}%` (zero-closed `{pc['edt_root_zero_closed']}`) vs "
                    f"`{peer}={pc['peer_median_root_gap_closed_pct']}%` (zero-closed `{pc['peer_root_zero_closed']}`); "
                    f"`{peer}` closed >=25pp more on `{pc['peer_root_gt25pp_wins']}` instances."
                )
            lines.append(
                f"- **Primal finding:** `{peer}`-only feasible=`{pc['peer_only_feasible']}`, "
                f"`edt`-only feasible=`{pc['edt_only_feasible']}`, "
                f"median time-to-first-feasible (`{pc['ttff_paired']}` paired): "
                f"`edt={pc['edt_median_ttff_s']}s` vs `{peer}={pc['peer_median_ttff_s']}s`."
            )
            if peer == "popso" and pc.get("popso_profile_loaded"):
                lines.append(
                    f"- **`popso` barrier & restarts:** barrier used on `{pc['popso_barrier_used_count']}` instances "
                    f"(solved: `popso={pc['popso_barrier_popso_solved']}`, `edt={pc['popso_barrier_edt_solved']}`), "
                    f"restarts triggered on `{pc['popso_restarts_used_count']}` instances."
                )
                if pc.get("popso_incumbent_first_sources"):
                    top_first = ", ".join(f"{k}:{v}" for k, v in list(pc["popso_incumbent_first_sources"].items())[:8])
                    lines.append(f"- **`popso` first-incumbent sources:** {top_first}")
                if pc.get("popso_incumbent_all_sources"):
                    top_all = ", ".join(f"{k}:{v}" for k, v in list(pc["popso_incumbent_all_sources"].items())[:8])
                    lines.append(f"- **`popso` all-incumbent sources:** {top_all}")
            lines.append("")

    if summary.get("strata_breakdown"):
        lines.append("## Breakdown by MIPLIB stratum")
        lines.append("")
        slist = list(summary["solver_metrics"].keys())
        hdr = "| Stratum | N | " + " | ".join(f"{s} (solv/feas/SGM10/gap%)" for s in slist) + " |"
        sep = "| --- | ---: | " + " | ".join("---:" for _ in slist) + " |"
        lines.append(hdr)
        lines.append(sep)
        for st_name, smap in summary["strata_breakdown"].items():
            n_inst = next(iter(smap.values()))["n"] if smap else 0
            cells = []
            for s in slist:
                d = smap.get(s) or {}
                g_str = f"{d['mean_unsolv_gap_pct']:.1f}%" if d.get("mean_unsolv_gap_pct") is not None else "-"
                cells.append(f"{d.get('solved', 0)}/{d.get('feasible', 0)}/{d.get('sgm10_s', '-')}s/{g_str}")
            lines.append(f"| `{st_name}` | {n_inst} | " + " | ".join(cells) + " |")
        lines.append("")

    if summary.get("structure_breakdown"):
        lines.append("## Breakdown by dominant MIPLIB row class (from `popso` profile)")
        lines.append("")
        slist = list(summary["solver_metrics"].keys())
        hdr = "| Dominant row class | N | " + " | ".join(f"{s} (solv/feas/SGM10)" for s in slist) + " |"
        sep = "| --- | ---: | " + " | ".join("---:" for _ in slist) + " |"
        lines.append(hdr)
        lines.append(sep)
        for cls_name, smap in summary["structure_breakdown"].items():
            n_inst = next(iter(smap.values()))["n"] if smap else 0
            cells = []
            for s in slist:
                d = smap.get(s) or {}
                cells.append(f"{d.get('solved', 0)}/{d.get('feasible', 0)}/{d.get('sgm10_s', '-')}s")
            lines.append(f"| `{cls_name}` | {n_inst} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## Time-horizon solve curve")
    lines.append("")
    horizons = list(next(iter(summary["horizon_curve"].values()), {}).keys())
    if horizons:
        lines.append("| Solver | " + " | ".join(horizons) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in horizons) + " |")
        for solver, hmap in summary["horizon_curve"].items():
            lines.append(f"| `{solver}` | " + " | ".join(str(hmap.get(h, 0)) for h in horizons) + " |")
        lines.append("")

    lines.append("## Unsolved `edt-solver` bottleneck taxonomy")
    lines.append("")
    lines.append("| Bottleneck category | All unsolved | Rival-solved (high ROI) | Sample instances |")
    lines.append("| --- | ---: | ---: | --- |")
    for cat, cnt in summary["bottlenecks_all_unsolved"].items():
        rcnt = summary["bottlenecks_rival_solved"].get(cat, 0)
        ex = ", ".join(summary["bottleneck_examples"].get(cat, [])[:5])
        lines.append(f"| `{cat}` | {cnt} | {rcnt} | {ex} |")
    lines.append("")
    tw = cov.get("tail_window_s", 60.0)
    lines.append(
        f"Trace trajectory across all unsolved runs (last `{tw:.0f}s`): `{cov['unsolved_still_improving_last_60s']}` still closing gap, "
        f"`{cov['unsolved_flatlined_last_60s']}` flatlined, "
        f"`{cov['unsolved_trace_unclassified']}` unclassified (shorter than `{1.5 * tw:.0f}s` or no bound sample before tail window)."
    )
    lines.append("")

    if summary.get("reference_decomposition_all"):
        lines.append("## Reference-objective decomposition (vs MIPLIB `.solu`)")
        lines.append("")
        lines.append("| State at termination | All unsolved | Rival-solved | Rival-solved samples |")
        lines.append("| --- | ---: | ---: | --- |")
        for state, cnt in summary["reference_decomposition_all"].items():
            rcnt = summary["reference_decomposition_rival_solved"].get(state, 0)
            ex = ", ".join(summary["reference_decomposition_examples"].get(state, [])[:8])
            lines.append(f"| `{state}` | {cnt} | {rcnt} | {ex} |")
        lines.append("")

    lines.append("## 19-component profiler rollup (`edt-solver`)")
    lines.append("")
    lines.append("| Component | Total time (s) | Share (%) | Total work units | Calls | Dominant (>=40% time) instances |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["profiler_rollup"]:
        lines.append(
            f"| `{row['component']}` | {row['time_s']:.1f} | {row['time_pct']:.1f}% | "
            f"{row['work_units']:,} | {row['calls']:,} | {row['dominant_instances']} |"
        )
    lines.append("")

    lines.append("## Cutting plane family rollup (`edt-solver`)")
    lines.append("")
    lines.append("| Family | Generated | Applied | Instances applied | Total time (s) | Cum. bound gain |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for fam, d in summary["cuts_by_family"].items():
        lines.append(
            f"| `{fam}` | {int(d['generated']):,} | {int(d['applied']):,} | "
            f"{int(d['instances_applied'])} | {d['time_s']:.1f} | {d['bound_gain']:.2f} |"
        )
    lines.append("")

    lines.append("## Primal heuristic rollup (`edt-solver`)")
    lines.append("")
    lines.append("| Heuristic | Calls | Feasible | Improved | Total time (s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name, d in summary["heuristics"].items():
        lines.append(
            f"| `{name}` | {int(d['calls']):,} | {int(d['feasible']):,} | "
            f"{int(d['improved']):,} | {d['time_s']:.1f} |"
        )
    lines.append("")

    lines.append("## Presolve pass rollup (`edt-solver`)")
    lines.append("")
    lines.append("| Pass | Calls | Bounds tightened | Coeffs tightened | Substitutions | Rows removed | Time (s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, d in summary["presolve_passes"].items():
        lines.append(
            f"| `{name}` | {int(d['calls']):,} | {int(d['bounds_tightened']):,} | "
            f"{int(d['coeffs_tightened']):,} | {int(d['vars_substituted']):,} | "
            f"{int(d['rows_removed']):,} | {d['time_s']:.1f} |"
        )
    lines.append("")

    lines.append("## LP and search engine totals (`edt-solver`)")
    lines.append("")
    lp = summary["lp_telemetry"]
    st = summary["search_telemetry"]
    lines.append(
        f"- **LP:** solves=`{int(lp.get('solves', 0)):,}`, warm_starts=`{int(lp.get('warm_starts', 0)):,}`, "
        f"refactors=`{int(lp.get('refactorizations', 0)):,}` "
        f"(basis=`{int(lp.get('refactor_basis_change', 0)):,}`, limit=`{int(lp.get('refactor_update_limit', 0)):,}`, "
        f"num=`{int(lp.get('refactor_numerical', 0)):,}`, cert=`{int(lp.get('refactor_certificate', 0)):,}`), "
        f"singular_rebuilds=`{int(lp.get('singular_rebuilds', 0)):,}`, "
        f"degenerate_pivots=`{int(lp.get('degenerate_pivots', 0)):,}`, bound_flips=`{int(lp.get('bound_flips', 0)):,}`"
    )
    lines.append(
        f"- **LP time breakdown (s):** solve=`{lp.get('solve_time_s', 0):.1f}`, factor=`{lp.get('factor_time_s', 0):.1f}` "
        f"(basis=`{lp.get('factor_basis_change_s', 0):.1f}`, limit=`{lp.get('factor_update_limit_s', 0):.1f}`, "
        f"num=`{lp.get('factor_numerical_s', 0):.1f}`, cert=`{lp.get('factor_certificate_s', 0):.1f}`), "
        f"ftran=`{lp.get('ftran_time_s', 0):.1f}` (flip=`{lp.get('flip_ftran_time_s', 0):.1f}`), "
        f"btran=`{lp.get('btran_time_s', 0):.1f}`, pricing=`{lp.get('pricing_time_s', 0):.1f}` "
        f"(dense=`{int(lp.get('pricing_dense_pivots', 0)):,}`, sparse=`{int(lp.get('pricing_sparse_pivots', 0)):,}`), "
        f"safe_dual=`{lp.get('safe_dual_time_s', 0):.1f}` (`{int(lp.get('safe_dual_calls', 0)):,}` calls, "
        f"fast/exact cols=`{int(lp.get('safe_dual_fast_cols', 0)):,}/{int(lp.get('safe_dual_exact_cols', 0)):,}`, "
        f"recover=`{int(lp.get('safe_dual_recover_calls', 0)):,}`, refac=`{int(lp.get('safe_dual_refactor_calls', 0)):,}`)"
    )
    lines.append(
        f"- **Search:** root_cut_rounds=`{int(st.get('root_cut_rounds', 0)):,}`, "
        f"restarts(root/tree)=`{int(st.get('root_restarts', 0))}/{int(st.get('tree_restarts', 0))}`, "
        f"strong_branch_calls=`{int(st.get('strong_branch_calls', 0)):,}` "
        f"(`{st.get('strong_branch_time_s', 0):.1f}s`), "
        f"pruned_bound=`{int(st.get('nodes_pruned_bound', 0)):,}`, "
        f"pruned_inf=`{int(st.get('nodes_pruned_infeasible', 0)):,}`, "
        f"integral=`{int(st.get('nodes_integral', 0)):,}`, "
        f"numerical_errors=`{int(st.get('numerical_errors', 0)):,}` "
        f"(recoveries=`{int(st.get('numerical_recoveries', 0)):,}`), "
        f"unresolved_fathomed=`{int(st.get('unresolved_nodes_fathomed', 0)):,}`"
    )
    cp = summary.get("cut_pool_telemetry") or {}
    ep = summary.get("lp_epochs_telemetry") or {}
    if any(cp.values()) or any(ep.values()):
        lines.append(
            f"- **Cut pool & LP epochs:** pool_inserted=`{int(cp.get('pool_inserted', 0)):,}`, "
            f"pool_reentered=`{int(cp.get('pool_reentered', 0)):,}`, "
            f"lp_retired=`{int(cp.get('lp_retired_to_pool', 0)):,}`, "
            f"epoch_transitions=`{int(ep.get('epoch_transitions', 0)):,}`, "
            f"remap_ok/fb=`{int(ep.get('basis_remap_success', 0)):,}/{int(ep.get('basis_remap_fallback', 0)):,}`, "
            f"tree_purged=`{int(ep.get('tree_lp_cuts_purged', 0)):,}`, "
            f"tree_pool_cuts=`{int(ep.get('tree_cuts_from_pool', 0)):,}`, "
            f"tree_fresh_cuts=`{int(ep.get('tree_cuts_fresh', 0)):,}`, "
            f"epoch_rebuild=`{ep.get('lp_epoch_rebuild_s', 0):.2f}s`"
        )
    if summary.get("root_cut_stop_reasons"):
        top_rs = ", ".join(f"{k}:{v}" for k, v in summary["root_cut_stop_reasons"].items())
        lines.append(f"- **Root cut stop reasons:** {top_rs}")
    if summary.get("edt_incumbent_first_sources"):
        top_ef = ", ".join(f"{k}:{v}" for k, v in list(summary["edt_incumbent_first_sources"].items())[:8])
        lines.append(f"- **`edt-solver` first-incumbent sources:** {top_ef}")
    lines.append("")

    lines.append("## Top 25 easiest rival-solved instances that `edt-solver` failed to solve")
    lines.append("")
    peer_cols = peers if peers else ["highs", "scip"]
    lines.append(
        "| Instance | " + " | ".join(f"{p} (s)" for p in peer_cols) + " | edt status | edt gap % | edt nodes | Bottleneck | "
        "Phases (pre/rlp/cut/heu/src s) | RSS (MiB) |"
    )
    lines.append("| --- | " + " | ".join("---:" for _ in peer_cols) + " | --- | ---: | ---: | --- | --- | ---: |")
    for item in summary["top_high_impact_gaps"][:25]:
        per_peer = item.get("per_peer_s") or {}
        pvals = []
        for p in peer_cols:
            v = per_peer.get(p, item.get(f"{p}_s"))
            pvals.append(f"{v:.2f}" if v is not None else "-")
        gp = f"{item['edt_gap_pct']:.2f}" if item["edt_gap_pct"] is not None else "-"
        nd = f"{item['edt_nodes']:,}" if item["edt_nodes"] is not None else "-"
        p = item["phases_s"]
        ph = f"{p['presolve']}/{p['root_lp']}/{p['cuts']}/{p['heur']}/{p['search']}"
        rss = f"{item['peak_rss_mb']:.0f}" if item["peak_rss_mb"] is not None else "-"
        lines.append(
            f"| `{item['instance']}` | " + " | ".join(pvals) + f" | {item['edt_status']} | {gp} | {nd} | "
            f"`{item['bottleneck']}` | {ph} | {rss} |"
        )
    lines.append("")

    if summary["failures"]:
        verif_fails = [f for f in summary["failures"] if f["status"] != "TIMEOUT"]
        timeout_fails = [f for f in summary["failures"] if f["status"] == "TIMEOUT"]
        lines.append("## Verification failures and watchdog timeouts")
        lines.append("")
        if verif_fails:
            lines.append("### Verification / `.solu` mismatches")
            lines.append("")
            for f in verif_fails:
                lines.append(
                    f"- `{f['instance']}` (`{f['solver']}`): status={f['status']} "
                    f"check_ok={f['check_ok']} solchecker_ok={f['solchecker_ok']} solu_ok={f['solu_ok']} "
                    f"errors={f['errors']}"
                )
            lines.append("")
        if timeout_fails:
            lines.append("### Watchdog timeouts (exceeded time limit + 30s grace)")
            lines.append("")
            for f in timeout_fails:
                lines.append(f"- `{f['instance']}` (`{f['solver']}`): errors={f['errors']}")
            lines.append("")
    else:
        lines.append("## Correctness failures")
        lines.append("")
        lines.append("Zero soundness or verification failures across all runs.")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze downloaded benchmark CSV and raw edt-solver telemetry.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to `<run_id>.csv`.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Optional explicit `<run_id>_artifacts` dir.")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional markdown report output path.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional summary JSON output path.")
    args = parser.parse_args()

    csv_path = args.csv.resolve()
    summary = analyze_run(csv_path, artifacts_dir=args.artifacts_dir)
    report_path = args.report_out or csv_path.with_name(csv_path.stem + "_report.md")
    json_path = args.json_out or csv_path.with_name(csv_path.stem + "_profile_summary.json")

    report_path.write_text(render_markdown_report(summary), encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Report written:  {report_path}")
    print(f"Summary written: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
