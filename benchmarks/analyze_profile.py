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


def _read_trace_trajectory(trace_path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "events": 0,
        "last_phase": None,
        "last_time_s": None,
        "last_nodes": None,
        "last_lp_iters": None,
        "first_incumbent_s": None,
        "gap_at_30s": None,
        "gap_at_60s": None,
        "gap_at_120s": None,
        "gap_at_240s": None,
        "gap_final": None,
        "still_improving_last_60s": None,
    }
    if trace_path is None or not trace_path.exists():
        return out

    samples: list[tuple[float, float | None, float | None]] = []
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
                if p_val is not None and out["first_incumbent_s"] is None and t_val is not None:
                    out["first_incumbent_s"] = t_val
                if t_val is not None and (p_val is not None or d_val is not None):
                    samples.append((t_val, p_val, d_val))
    except OSError:
        return out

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

    if samples:
        out["gap_at_30s"] = _gap_at(30.0)
        out["gap_at_60s"] = _gap_at(60.0)
        out["gap_at_120s"] = _gap_at(120.0)
        out["gap_at_240s"] = _gap_at(240.0)
        last_t, last_p, last_d = samples[-1]
        out["gap_final"] = _gap_pct(last_p, last_d)
        if last_t >= 90.0:
            earlier_t = last_t - 60.0
            earlier_sample = None
            for ts, p, d in samples:
                if ts <= earlier_t:
                    earlier_sample = (p, d)
            if earlier_sample is not None:
                ep, ed = earlier_sample
                g_early = _gap_pct(ep, ed)
                g_end = out["gap_final"]
                if g_early is not None and g_end is not None:
                    out["still_improving_last_60s"] = (g_early - g_end) > 0.1
                elif ep is None and last_p is not None:
                    out["still_improving_last_60s"] = True
                elif ed is not None and last_d is not None:
                    out["still_improving_last_60s"] = abs(last_d - ed) > 1e-4 * max(1.0, abs(ed))
                else:
                    out["still_improving_last_60s"] = False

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


def analyze_run(csv_path: Path, artifacts_dir: Path | None = None) -> dict[str, Any]:
    results = _load_csv_results(csv_path)
    solu_map = bench.parse_solu(bench.SOLU_FILE)
    meta_path = bench.meta_path_for_csv(csv_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    time_limit = float(meta.get("time_limit_s") or max((r.wall_time_s for r in results), default=300.0))

    if artifacts_dir is None:
        candidate = csv_path.with_name(csv_path.stem + "_artifacts")
        if candidate.exists():
            artifacts_dir = candidate

    solvers = sorted({r.solver for r in results}, key=lambda s: (0 if s == "edt-solver" else 1, s))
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
            "common_solved_count": len(common_solved_insts),
            "common_sgm_time_s": bench.shifted_geom_mean(common_times, shift=10.0) if common_times else None,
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
    overlap = {
        "edt_solved": len(edt_solved_set),
        "highs_solved": len(highs_solved_set),
        "scip_solved": len(scip_solved_set),
        "highs_only_vs_edt": len(highs_solved_set - edt_solved_set),
        "scip_only_vs_edt": len(scip_solved_set - edt_solved_set),
        "either_rival_not_edt": len((highs_solved_set | scip_solved_set) - edt_solved_set),
        "edt_not_highs": len(edt_solved_set - highs_solved_set),
        "edt_not_scip": len(edt_solved_set - scip_solved_set),
        "edt_unique": len(edt_solved_set - highs_solved_set - scip_solved_set),
    }

    horizons = [1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 180.0, 300.0]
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
            "time_s": 0.0,
        }
    )
    lp_agg: dict[str, float] = defaultdict(float)
    search_agg: dict[str, float] = defaultdict(float)

    bottlenecks: Counter[str] = Counter()
    bottlenecks_rival_solved: Counter[str] = Counter()
    bottleneck_examples: dict[str, list[str]] = defaultdict(list)
    ref_decomp_all: Counter[str] = Counter()
    ref_decomp_rival_solved: Counter[str] = Counter()
    ref_decomp_examples: dict[str, list[str]] = defaultdict(list)

    trace_improving_yes = 0
    trace_improving_no = 0
    trace_unclassified = 0
    raw_json_loaded = 0
    raw_trace_loaded = 0
    high_impact_gaps: list[dict[str, Any]] = []
    failure_details: list[dict[str, Any]] = []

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

        trace_info = _read_trace_trajectory(trace_p)
        if trace_info["events"] > 0:
            raw_trace_loaded += 1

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
                presolve_agg[pname]["time_s"] += float(entry.get("time_s") or 0.0)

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
            ):
                lp_agg[key] += float(lp.get(key) or 0.0)

            st = tel.get("search") or {}
            for key in (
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

        if not _is_solved(r):
            peers = by_inst[r.instance]
            solu_entry = solu_map.get(r.instance)
            cat = classify_unsolved_bottleneck(r, raw_json, trace_info, peers, solu_entry=solu_entry)
            bottlenecks[cat] += 1
            ref_state = classify_reference_state(r, solu_entry)
            ref_decomp_all[ref_state] += 1
            rival_solved = any(
                _is_solved(peers[s]) for s in ("highs", "scip") if s in peers
            )
            if rival_solved:
                bottlenecks_rival_solved[cat] += 1
                ref_decomp_rival_solved[ref_state] += 1
                if len(ref_decomp_examples[ref_state]) < 10:
                    ref_decomp_examples[ref_state].append(r.instance)
            if len(bottleneck_examples[cat]) < 8:
                bottleneck_examples[cat].append(r.instance)

            if trace_info["still_improving_last_60s"] is True:
                trace_improving_yes += 1
            elif trace_info["still_improving_last_60s"] is False:
                trace_improving_no += 1
            else:
                trace_unclassified += 1

            if rival_solved:
                best_rival_t = min(
                    peers[s].wall_time_s
                    for s in ("highs", "scip")
                    if s in peers and _is_solved(peers[s])
                )
                high_impact_gaps.append(
                    {
                        "instance": r.instance,
                        "best_rival_s": round(best_rival_t, 2),
                        "highs_s": round(peers["highs"].wall_time_s, 2)
                        if "highs" in peers and _is_solved(peers["highs"])
                        else None,
                        "scip_s": round(peers["scip"].wall_time_s, 2)
                        if "scip" in peers and _is_solved(peers["scip"])
                        else None,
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

    return {
        "csv_path": str(csv_path),
        "meta": meta,
        "time_limit_s": time_limit,
        "solver_metrics": solver_metrics,
        "overlap": overlap,
        "horizon_curve": horizon_curve,
        "raw_telemetry_coverage": {
            "edt_rows": len(by_solver.get("edt-solver", [])),
            "raw_json_loaded": raw_json_loaded,
            "raw_trace_loaded": raw_trace_loaded,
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
    )
    if meta.get("modal_cpu_models"):
        lines.append(f"- **Modal CPU models observed:** `{meta['modal_cpu_models']}`")
    lines.append("")

    lines.append("## Headline Mittelmann comparison")
    lines.append("")
    lines.append(
        "| Solver | Version | Run | Solved | Failures | Feasible | SGM10s (all) | SGM10s (common) | "
        "Mean unsolv gap % | Median RSS (MiB) | Max RSS (MiB) | CPU starved |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for solver, m in summary["solver_metrics"].items():
        sgm_all = f"{m['sgm_time_s']:.2f}" if m["sgm_time_s"] is not None else "-"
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
            f"{m['feasible']} | {sgm_all} | {sgm_com} | {ugap} | {med_rss} | {max_rss} | {m['cpu_starved']} |"
        )
    lines.append("")

    ov = summary["overlap"]
    lines.append(
        f"Commonly solved by all solvers: `{next(iter(summary['solver_metrics'].values()))['common_solved_count']}`. "
        f"Solved by HiGHS or SCIP but not `edt-solver`: `{ov['either_rival_not_edt']}` "
        f"(HiGHS-only vs edt: `{ov['highs_only_vs_edt']}`, SCIP-only vs edt: `{ov['scip_only_vs_edt']}`). "
        f"Solved by `edt-solver` only: `{ov['edt_unique']}`."
    )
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
    lines.append(
        f"Trace trajectory across all unsolved runs: `{cov['unsolved_still_improving_last_60s']}` still closing gap "
        f"in the last 60s, `{cov['unsolved_flatlined_last_60s']}` flatlined, "
        f"`{cov['unsolved_trace_unclassified']}` unclassified (<90s or no bound sample before final 60s)."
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
        f"btran=`{lp.get('btran_time_s', 0):.1f}`, pricing=`{lp.get('pricing_time_s', 0):.1f}`, "
        f"safe_dual=`{lp.get('safe_dual_time_s', 0):.1f}` (`{int(lp.get('safe_dual_calls', 0)):,}` calls)"
    )
    lines.append(
        f"- **Search:** strong_branch_calls=`{int(st.get('strong_branch_calls', 0)):,}` "
        f"(`{st.get('strong_branch_time_s', 0):.1f}s`), "
        f"pruned_bound=`{int(st.get('nodes_pruned_bound', 0)):,}`, "
        f"pruned_inf=`{int(st.get('nodes_pruned_infeasible', 0)):,}`, "
        f"integral=`{int(st.get('nodes_integral', 0)):,}`, "
        f"numerical_errors=`{int(st.get('numerical_errors', 0)):,}` "
        f"(recoveries=`{int(st.get('numerical_recoveries', 0)):,}`), "
        f"unresolved_fathomed=`{int(st.get('unresolved_nodes_fathomed', 0)):,}`"
    )
    lines.append("")

    lines.append("## Top 25 easiest rival-solved instances that `edt-solver` failed to solve")
    lines.append("")
    lines.append(
        "| Instance | HiGHS (s) | SCIP (s) | edt status | edt gap % | edt nodes | Bottleneck | "
        "Phases (pre/rlp/cut/heu/src s) | RSS (MiB) |"
    )
    lines.append("| --- | ---: | ---: | --- | ---: | ---: | --- | --- | ---: |")
    for item in summary["top_high_impact_gaps"][:25]:
        hs = f"{item['highs_s']:.2f}" if item["highs_s"] is not None else "-"
        ss = f"{item['scip_s']:.2f}" if item["scip_s"] is not None else "-"
        gp = f"{item['edt_gap_pct']:.2f}" if item["edt_gap_pct"] is not None else "-"
        nd = f"{item['edt_nodes']:,}" if item["edt_nodes"] is not None else "-"
        p = item["phases_s"]
        ph = f"{p['presolve']}/{p['root_lp']}/{p['cuts']}/{p['heur']}/{p['search']}"
        rss = f"{item['peak_rss_mb']:.0f}" if item["peak_rss_mb"] is not None else "-"
        lines.append(
            f"| `{item['instance']}` | {hs} | {ss} | {item['edt_status']} | {gp} | {nd} | "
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
