#!/usr/bin/env python3
"""Compare solver presolve + pre-cut root LP against HiGHS and SCIP across a benchmark tier.

Usage:
    python3 benchmarks/presolve_diff.py --tier 2 --solvers edt-solver,highs,scip --time-limit 1.5 --jobs 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DISABLE_ALL_NON_PRESOLVE = (
    "cmir,flow_cover,knapsack_cover,zero_half,gmi,"
    "diving,feas_jump,rens,rins_dive,rins_submip,polish_1opt,rounding"
)

RE_ORIG = re.compile(r"(?:MIP|LP)\s+\S+\s+has\s+(\d+)\s+rows?;\s+(\d+)\s+cols?;\s+(\d+)\s+nonzeros?")
RE_PRE_RED = re.compile(
    r"Presolve reductions:\s+rows\s+(\d+)\([^)]*\);\s+columns\s+(\d+)\([^)]*\);\s+nonzeros\s+(\d+)\([^)]*\)"
)
RE_PRE_STEP = re.compile(r"^\s*\d+\s+rows,\s+\d+\s+cols,\s+\d+\s+nonzeros\s+([0-9.]+)s")
RE_DUAL = re.compile(r"^\s*Dual bound\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
RE_STATUS = re.compile(r"^\s*Status\s+(.+?)\s*$")
RE_NODE_ROW = re.compile(
    r"^\s*(?:[A-Za-z]\s+)?(\d+)\s+\d+\s+\d+\s+[0-9.]+%\s+"
    r"([+-]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf))\s+"
    r"([+-]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf))\s+"
    r"(?:[0-9.]+%|Large|inf)\s+(\d+)\s+\d+\s+\d+\s+(\d+)\s+([0-9.]+)s"
)


def parse_float(tok: str) -> float | None:
    if tok in ("inf", "+inf", "-inf", "Large"):
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def run_highs_root(mps: Path, time_limit: float) -> dict:
    if shutil.which("highs") is None:
        return {"h_err": "highs binary not found", "h_wall_s": 0.0}
    with tempfile.TemporaryDirectory(prefix="hpre_") as td:
        opt = Path(td) / "h.opt"
        opt.write_text(
            f"threads = 1\nmip_max_nodes = 1\nmip_heuristic_effort = 0\ntime_limit = {time_limit}\n"
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["highs", str(mps), "--options_file", str(opt)],
                capture_output=True,
                text=True,
                check=False,
                timeout=time_limit + 8.0,
            )
        except subprocess.TimeoutExpired:
            return {"h_err": "timeout", "h_wall_s": time.perf_counter() - t0}
        wall = time.perf_counter() - t0
        out = proc.stdout

        orig_r = orig_c = orig_nz = None
        h_r = h_c = h_nz = None
        h_pre_s = 0.0
        h_pre_solved = False
        h_root_lp = None
        h_dual = None
        h_status = "UNKNOWN"

        last_cuts = 0
        for line in out.splitlines():
            if orig_r is None and (m := RE_ORIG.search(line)):
                orig_r, orig_c, orig_nz = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if m := RE_PRE_STEP.match(line):
                h_pre_s = float(m.group(1))
            if m := RE_PRE_RED.search(line):
                h_r, h_c, h_nz = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if (
                "Presolve: Optimal" in line
                or "Presolve: Infeasible" in line
                or "Presolve: Unbounded" in line
            ):
                h_pre_solved = True
                h_r, h_c, h_nz = 0, 0, 0
            if m := RE_NODE_ROW.match(line):
                nodes = int(m.group(1))
                bound = parse_float(m.group(2))
                cuts = int(m.group(4))
                iters = int(m.group(5))
                last_cuts = cuts
                if nodes == 0 and cuts == 0 and iters > 0 and bound is not None:
                    h_root_lp = bound
            if m := RE_DUAL.match(line):
                h_dual = parse_float(m.group(1))
            if m := RE_STATUS.match(line):
                h_status = m.group(1).strip()

        parsed_log = bench.parse_highs_log(out)
        if parsed_log.get("presolve_s") is not None:
            h_pre_s = float(parsed_log["presolve_s"])

        if h_status == "Time limit reached" and last_cuts == 0:
            h_root_lp = None
        if h_pre_solved and h_root_lp is None and h_dual is not None:
            h_root_lp = h_dual

        return {
            "h_err": None,
            "h_orig_r": orig_r,
            "h_orig_c": orig_c,
            "h_orig_nz": orig_nz,
            "h_rows": h_r,
            "h_cols": h_c,
            "h_nnz": h_nz,
            "h_pre_s": h_pre_s,
            "h_pre_solved": h_pre_solved,
            "h_root_lp": h_root_lp,
            "h_dual": h_dual,
            "h_status": h_status,
            "h_wall_s": wall,
        }


def run_scip_root(mps: Path, time_limit: float) -> dict:
    if shutil.which("scip") is None:
        return {"sc_err": "scip binary not found", "sc_wall_s": 0.0}
    cmd = [
        "scip",
        "-r",
        "2026",
        "-c",
        f"set limits time {time_limit}",
        "-c",
        "set parallel maxnthreads 1",
        "-c",
        "set limits nodes 1",
        "-c",
        "set separating maxroundsroot 0",
        "-c",
        "set heuristics emphasis off",
        "-c",
        "set branching relpscost priority -1000000",
        "-c",
        f"read {mps}",
        "-c",
        "optimize",
        "-c",
        "display statistics",
        "-c",
        "quit",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=time_limit + 10.0,
        )
    except subprocess.TimeoutExpired:
        return {"sc_err": "timeout", "sc_wall_s": time.perf_counter() - t0}
    wall = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr
    parsed = bench.parse_scip_log(out)
    sc_pre_solved = bool(parsed.get("presolve_solved"))
    sc_root_lp = parsed.get("root_lp_bound")
    if sc_pre_solved and sc_root_lp is None and parsed.get("dual") is not None:
        sc_root_lp = parsed.get("dual")
    return {
        "sc_err": None if proc.returncode == 0 else f"exit={proc.returncode}",
        "sc_orig_r": parsed.get("orig_rows"),
        "sc_orig_c": parsed.get("orig_cols"),
        "sc_rows": 0 if sc_pre_solved else parsed.get("presolved_rows"),
        "sc_cols": 0 if sc_pre_solved else parsed.get("presolved_cols"),
        "sc_nnz": 0 if sc_pre_solved else parsed.get("presolved_nnz"),
        "sc_pre_s": float(parsed.get("presolve_s") or 0.0),
        "sc_root_lp_s": float(parsed.get("root_lp_s") or 0.0),
        "sc_pre_solved": sc_pre_solved,
        "sc_root_lp": sc_root_lp,
        "sc_dual": parsed.get("dual"),
        "sc_status": parsed.get("status", "UNKNOWN"),
        "sc_wall_s": wall,
    }


def run_solver_root(mps: Path, time_limit: float) -> dict:
    if not bench.RUST_SOLVER_BIN.exists():
        return {"s_err": f"missing binary {bench.RUST_SOLVER_BIN}", "s_wall_s": 0.0}
    with tempfile.TemporaryDirectory(prefix="spre_") as td:
        jp = Path(td) / "out.json"
        cmd = [
            str(bench.RUST_SOLVER_BIN),
            "solve",
            str(mps),
            "--node-limit",
            "1",
            "--time-limit",
            str(time_limit),
            "--threads",
            "1",
            "--seed",
            "2026",
            "--disable",
            DISABLE_ALL_NON_PRESOLVE,
            "--json-out",
            str(jp),
            "--quiet",
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=time_limit + 8.0,
            )
        except subprocess.TimeoutExpired:
            return {"s_err": "timeout", "s_wall_s": time.perf_counter() - t0}
        wall = time.perf_counter() - t0
        if not jp.exists():
            return {"s_err": f"exit={proc.returncode}", "s_wall_s": wall}
        data = json.loads(jp.read_text())
        tel = data.get("telemetry") or {}
        mat = tel.get("matrix") or {}
        phases = data.get("phases") or {}
        status = data.get("status", "UNKNOWN")
        nodes = data.get("nodes", 0)
        s_pre_solved = status in ("OPTIMAL", "INFEASIBLE") and nodes == 0
        s_root_lp = tel.get("root_lp_bound")
        if s_pre_solved and s_root_lp is None:
            s_root_lp = data.get("dual_bound")
        return {
            "s_err": None,
            "s_orig_r": mat.get("orig_rows"),
            "s_orig_c": mat.get("orig_cols"),
            "s_orig_nz": mat.get("orig_nnz"),
            "s_rows": 0 if s_pre_solved else mat.get("presolved_rows"),
            "s_cols": 0 if s_pre_solved else mat.get("presolved_cols"),
            "s_nnz": 0 if s_pre_solved else mat.get("presolved_nnz"),
            "s_pre_s": float(phases.get("presolve_s") or 0.0),
            "s_root_lp_s": float(phases.get("root_lp_s") or 0.0),
            "s_pre_solved": s_pre_solved,
            "s_root_lp": s_root_lp,
            "s_dual": data.get("dual_bound"),
            "s_status": status,
            "s_passes": tel.get("presolve_passes") or {},
            "s_wall_s": wall,
        }


def eval_instance(mps: Path, time_limit: float, solvers: list[str]) -> dict:
    inst = bench.instance_name(mps)
    row: dict = {"instance": inst}
    if any(bench.is_rust_solver_name(s) for s in solvers):
        row.update(run_solver_root(mps, time_limit))
    if "highs" in solvers:
        row.update(run_highs_root(mps, time_limit))
    if "scip" in solvers:
        row.update(run_scip_root(mps, time_limit))
    return row


def pct_removed(orig: int | None, red: int | None) -> float | None:
    if orig is None or red is None or orig == 0:
        return None
    return 100.0 * (orig - red) / orig


def _fmt_stat(vals: list[float], fn, suffix: str = "%") -> str:
    if not vals:
        return "-"
    return f"{fn(vals):.1f}{suffix}"


def _orig_dims(r: dict) -> tuple[int | None, int | None, int | None]:
    orig_r = r.get("s_orig_r") if r.get("s_orig_r") is not None else (
        r.get("h_orig_r") if r.get("h_orig_r") is not None else r.get("sc_orig_r")
    )
    orig_c = r.get("s_orig_c") if r.get("s_orig_c") is not None else (
        r.get("h_orig_c") if r.get("h_orig_c") is not None else r.get("sc_orig_c")
    )
    orig_nz = r.get("s_orig_nz") if r.get("s_orig_nz") is not None else r.get("h_orig_nz")
    return orig_r, orig_c, orig_nz


def _print_lp_comparison(rows: list[dict], a_label: str, a_key: str, b_label: str, b_key: str) -> list[tuple[float, dict]]:
    same = b_tighter = a_tighter = both_n = 0
    diffs: list[tuple[float, dict]] = []
    for r in rows:
        alp, blp = r.get(a_key), r.get(b_key)
        if alp is not None and blp is not None:
            both_n += 1
            scale = max(1.0, abs(alp), abs(blp))
            rel = (blp - alp) / scale
            if abs(rel) <= 1e-4:
                same += 1
            elif rel > 1e-4:
                b_tighter += 1
                diffs.append((rel, r))
            else:
                a_tighter += 1
    print(
        f"- **{a_label} vs {b_label}** (both solved={both_n}/{len(rows)}): "
        f"matched={same} | {b_label} strictly tighter={b_tighter} | {a_label} strictly tighter={a_tighter}"
    )
    return diffs


def _print_reduction_gaps(rows: list[dict], rival_label: str, rival_prefix: str, solvers: list[str]) -> None:
    lag_rows = []
    for r in rows:
        orig_r, orig_c, orig_nz = _orig_dims(r)
        sr = pct_removed(orig_r, r.get("s_rows"))
        sc = pct_removed(orig_c, r.get("s_cols"))
        sn = pct_removed(orig_nz, r.get("s_nnz"))
        rr = pct_removed(orig_r, r.get(f"{rival_prefix}_rows"))
        rc = pct_removed(orig_c, r.get(f"{rival_prefix}_cols"))
        rn = pct_removed(orig_nz, r.get(f"{rival_prefix}_nnz"))
        if sc is not None and rc is not None and sn is not None and rn is not None:
            lag = (rc - sc) + (rn - sn)
            if lag > 0.1:
                lag_rows.append((lag, rc - sc, rn - sn, (rr or 0.0) - (sr or 0.0), r))
    print(f"\n#### Top 15 Matrix Reduction Gaps ({rival_label} removed more than solver)")
    if not lag_rows:
        print("_No instances where rival reduced significantly more than solver._")
        return
    extra_hdr = " | SCIP (R, C, NNZ)" if ("scip" in solvers and rival_prefix != "sc") else (
        " | HiGHS (R, C, NNZ)" if ("highs" in solvers and rival_prefix != "h") else ""
    )
    extra_sep = " | ---: " if extra_hdr else ""
    print(f"| Instance | Orig (R, C, NNZ) | solver (R, C, NNZ) | {rival_label} (R, C, NNZ){extra_hdr} | dCol% | dNnz% |")
    print(f"| :--- | ---: | ---: | ---: {extra_sep}| ---: | ---: |")
    for _, dc, dn, _, r in sorted(lag_rows, key=lambda x: -x[0])[:15]:
        orig_r, orig_c, orig_nz = _orig_dims(r)
        extra_col = ""
        if "scip" in solvers and rival_prefix != "sc":
            extra_col = f" | ({r.get('sc_rows')},{r.get('sc_cols')},{r.get('sc_nnz')})"
        elif "highs" in solvers and rival_prefix != "h":
            extra_col = f" | ({r.get('h_rows')},{r.get('h_cols')},{r.get('h_nnz')})"
        print(
            f"| `{r['instance']}` | ({orig_r},{orig_c},{orig_nz}) | "
            f"({r.get('s_rows')},{r.get('s_cols')},{r.get('s_nnz')}) | "
            f"({r.get(f'{rival_prefix}_rows')},{r.get(f'{rival_prefix}_cols')},{r.get(f'{rival_prefix}_nnz')}){extra_col} | "
            f"{dc:+.1f}% | {dn:+.1f}% |"
        )


def _print_lp_gaps(diffs: list[tuple[float, dict]], rival_label: str, rival_prefix: str) -> None:
    print(f"\n#### Top 15 Pre-Cut Root LP Gaps ({rival_label} tighter than solver)")
    if not diffs:
        print(f"_No instances where {rival_label} achieved a tighter pre-cut root LP than solver._")
        return
    print(f"| Instance | solver LP | {rival_label} LP | RelDiff | solver NNZ | {rival_label} NNZ |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for rel, r in sorted(diffs, key=lambda x: -x[0])[:15]:
        print(
            f"| `{r['instance']}` | {r['s_root_lp']:.4g} | {r[f'{rival_prefix}_root_lp']:.4g} | "
            f"{rel * 100:.2f}% | {r.get('s_nnz')} | {r.get(f'{rival_prefix}_nnz')} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="3-way presolve + pre-cut root LP comparison (edt-solver vs HiGHS vs SCIP)."
    )
    parser.add_argument("--tier", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument(
        "--solvers",
        type=str,
        default="edt-solver,highs,scip",
        help="Comma-separated solvers to compare (subset of edt-solver,highs,scip).",
    )
    parser.add_argument("--time-limit", type=float, default=1.5)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on instance count.")
    args = parser.parse_args()

    valid_solvers = ("edt-solver", "highs", "scip")
    raw_solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
    solvers = [bench.RUST_SOLVER_NAME if bench.is_rust_solver_name(s) else s for s in raw_solvers]
    for s in solvers:
        if s not in valid_solvers:
            parser.error(f"Unknown solver '{s}'; choose from {','.join(valid_solvers)}")

    if args.tier == 0:
        instances = sorted(bench.FIXTURE_DIR.glob("*.mps")) + sorted(bench.REGRESSION_DIR.glob("*.mps"))
    else:
        instances = bench.fetch_tier(args.tier, jobs=max(2, args.jobs))
    if args.limit > 0:
        instances = instances[: args.limit]

    print(
        f"Presolve + Root-LP Diff on Tier {args.tier} ({len(instances)} instances) | "
        f"solvers={','.join(solvers)} | limit={args.time_limit}s | jobs={args.jobs}"
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda p: eval_instance(p, args.time_limit, solvers), instances))
    total_wall = time.perf_counter() - t0

    # Save CSV
    results_dir = bench.BENCH_DIR / "results" / "latest"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = results_dir / f"presolve_diff_tier{args.tier}_{ts}.csv"
    fieldnames = [
        "instance",
        "s_err",
        "h_err",
        "sc_err",
        "s_orig_r",
        "s_orig_c",
        "s_orig_nz",
        "s_rows",
        "s_cols",
        "s_nnz",
        "h_rows",
        "h_cols",
        "h_nnz",
        "sc_rows",
        "sc_cols",
        "sc_nnz",
        "s_pre_s",
        "s_root_lp_s",
        "h_pre_s",
        "sc_pre_s",
        "sc_root_lp_s",
        "s_pre_solved",
        "h_pre_solved",
        "sc_pre_solved",
        "s_root_lp",
        "h_root_lp",
        "sc_root_lp",
        "s_status",
        "h_status",
        "sc_status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    prefix_map = {"edt-solver": ("s", "edt-solver"), "highs": ("h", "HiGHS"), "scip": ("sc", "SCIP")}
    ok_counts = {
        s: sum(1 for r in rows if r.get(f"{prefix_map[s][0]}_err") is None)
        for s in solvers
    }
    common = [
        r for r in rows if all(r.get(f"{prefix_map[s][0]}_err") is None for s in solvers)
    ]

    ok_summary = " | ".join(f"{s} ok={ok_counts[s]}/{len(rows)}" for s in solvers)
    print(f"\nCompleted in {total_wall:.1f}s | {ok_summary} | common={len(common)}/{len(rows)}")
    print(f"Saved CSV -> {csv_path}")

    # 1. Per-pass presolve telemetry for edt-solver
    if "edt-solver" in solvers:
        s_ok = [r for r in rows if r.get("s_err") is None]
        pass_agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for r in s_ok:
            for pname, st in (r.get("s_passes") or {}).items():
                for k in (
                    "calls",
                    "bounds_tightened",
                    "coeffs_tightened",
                    "vars_substituted",
                    "rows_removed",
                    "nnz_delta",
                    "time_s",
                ):
                    pass_agg[pname][k] += st.get(k, 0)

        print("\n### 1. Per-Pass Presolve Telemetry (sum across solver runs)")
        print("| Pass | Calls | Bounds | Coeffs | Subs | RowsRm | NnzDelta | Time |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pname, st in sorted(pass_agg.items(), key=lambda kv: -kv[1]["time_s"]):
            print(
                f"| `{pname}` | {int(st['calls'])} | {int(st['bounds_tightened'])} | "
                f"{int(st['coeffs_tightened'])} | {int(st['vars_substituted'])} | "
                f"{int(st['rows_removed'])} | {int(st['nnz_delta']):+d} | {st['time_s']:.3f}s |"
            )

    # 2. Aggregate matrix shrinkage across all selected solvers on common instances
    stats_by_solver: dict[str, dict[str, list[float] | int]] = {}
    s_nz_grew: list[tuple[int, dict]] = []
    for s in solvers:
        pfx = prefix_map[s][0]
        r_pct, c_pct, nz_pct, pre_times = [], [], [], []
        pre_solved_n = 0
        nz_grew_n = 0
        for r in common:
            orig_r, orig_c, orig_nz = _orig_dims(r)
            rp = pct_removed(orig_r, r.get(f"{pfx}_rows"))
            cp = pct_removed(orig_c, r.get(f"{pfx}_cols"))
            np_ = pct_removed(orig_nz, r.get(f"{pfx}_nnz"))
            if rp is not None:
                r_pct.append(rp)
            if cp is not None:
                c_pct.append(cp)
            if np_ is not None:
                nz_pct.append(np_)
            if r.get(f"{pfx}_nnz") is not None and orig_nz is not None and r[f"{pfx}_nnz"] > orig_nz:
                nz_grew_n += 1
                if s == "edt-solver":
                    s_nz_grew.append((r["s_nnz"] - orig_nz, r))
            if r.get(f"{pfx}_pre_solved"):
                pre_solved_n += 1
            if r.get(f"{pfx}_pre_s") is not None:
                pre_times.append(float(r[f"{pfx}_pre_s"]))
        stats_by_solver[s] = {
            "r_pct": r_pct,
            "c_pct": c_pct,
            "nz_pct": nz_pct,
            "pre_times": pre_times,
            "pre_solved": pre_solved_n,
            "nz_grew": nz_grew_n,
        }

    labels = [prefix_map[s][1] for s in solvers]
    print(f"\n### 2. Aggregate Matrix Shrinkage ({' vs '.join(labels)}, n={len(common)})")
    print("| Metric | " + " | ".join(labels) + " |")
    print("| :--- | " + " | ".join("---:" for _ in solvers) + " |")
    print(
        "| Presolve solved outright | "
        + " | ".join(str(stats_by_solver[s]["pre_solved"]) for s in solvers)
        + " |"
    )
    print(
        "| Mean rows removed | "
        + " | ".join(_fmt_stat(stats_by_solver[s]["r_pct"], statistics.mean) for s in solvers)
        + " |"
    )
    print(
        "| Median rows removed | "
        + " | ".join(_fmt_stat(stats_by_solver[s]["r_pct"], statistics.median) for s in solvers)
        + " |"
    )
    print(
        "| Mean cols removed | "
        + " | ".join(_fmt_stat(stats_by_solver[s]["c_pct"], statistics.mean) for s in solvers)
        + " |"
    )
    print(
        "| Median cols removed | "
        + " | ".join(_fmt_stat(stats_by_solver[s]["c_pct"], statistics.median) for s in solvers)
        + " |"
    )
    print(
        "| Mean nnz removed | "
        + " | ".join(_fmt_stat(stats_by_solver[s]["nz_pct"], statistics.mean) for s in solvers)
        + " |"
    )
    print(
        "| Median nnz removed | "
        + " | ".join(_fmt_stat(stats_by_solver[s]["nz_pct"], statistics.median) for s in solvers)
        + " |"
    )
    print(
        "| Total presolve time | "
        + " | ".join(f"{sum(stats_by_solver[s]['pre_times']):.2f}s" for s in solvers)
        + " |"
    )
    print(
        "| Median presolve time | "
        + " | ".join(
            f"{statistics.median(stats_by_solver[s]['pre_times']):.4f}s"
            if stats_by_solver[s]["pre_times"]
            else "-"
            for s in solvers
        )
        + " |"
    )
    print(
        "| Instances with NNZ fill-in | "
        + " | ".join(str(stats_by_solver[s]["nz_grew"]) for s in solvers)
        + " |"
    )

    # 3. 3-way Pre-Cut Root LP Bound comparison
    print("\n### 3. Pre-Cut Root LP Bound Comparison")
    h_lp_diffs: list[tuple[float, dict]] = []
    sc_lp_diffs: list[tuple[float, dict]] = []
    if "edt-solver" in solvers and "highs" in solvers:
        sh_rows = [r for r in rows if r.get("s_err") is None and r.get("h_err") is None]
        h_lp_diffs = _print_lp_comparison(sh_rows, "edt-solver", "s_root_lp", "HiGHS", "h_root_lp")
    if "edt-solver" in solvers and "scip" in solvers:
        ssc_rows = [r for r in rows if r.get("s_err") is None and r.get("sc_err") is None]
        sc_lp_diffs = _print_lp_comparison(ssc_rows, "edt-solver", "s_root_lp", "SCIP", "sc_root_lp")
    if "highs" in solvers and "scip" in solvers:
        hsc_rows = [r for r in rows if r.get("h_err") is None and r.get("sc_err") is None]
        _print_lp_comparison(hsc_rows, "HiGHS", "h_root_lp", "SCIP", "sc_root_lp")

    # 4. Top Matrix Reduction Gaps vs HiGHS and vs SCIP
    if "edt-solver" in solvers and ("highs" in solvers or "scip" in solvers):
        print("\n### 4. Matrix Reduction Gaps")
        if "highs" in solvers:
            sh_rows = [r for r in rows if r.get("s_err") is None and r.get("h_err") is None]
            _print_reduction_gaps(sh_rows, "HiGHS", "h", solvers)
        if "scip" in solvers:
            ssc_rows = [r for r in rows if r.get("s_err") is None and r.get("sc_err") is None]
            _print_reduction_gaps(ssc_rows, "SCIP", "sc", solvers)

    # 5. Top Pre-Cut Root LP Gaps vs HiGHS and vs SCIP
    if "edt-solver" in solvers and ("highs" in solvers or "scip" in solvers):
        print("\n### 5. Pre-Cut Root LP Gaps")
        if "highs" in solvers:
            _print_lp_gaps(h_lp_diffs, "HiGHS", "h")
        if "scip" in solvers:
            _print_lp_gaps(sc_lp_diffs, "SCIP", "sc")

    # 6. Fill-In
    if s_nz_grew:
        print("\n### 6. Top 10 Instances Where edt-solver Presolve Increased NNZ (Fill-In)")
        hdr_cols = ["Instance", "Orig NNZ", "edt-solver NNZ"]
        if "highs" in solvers:
            hdr_cols.append("HiGHS NNZ")
        if "scip" in solvers:
            hdr_cols.append("SCIP NNZ")
        hdr_cols.append("Delta NNZ")
        print("| " + " | ".join(hdr_cols) + " |")
        print("| :--- | " + " | ".join("---:" for _ in hdr_cols[1:]) + " |")
        for delta, r in sorted(s_nz_grew, key=lambda x: -x[0])[:10]:
            _, _, orig_nz = _orig_dims(r)
            vals = [f"`{r['instance']}`", str(orig_nz), str(r.get("s_nnz"))]
            if "highs" in solvers:
                vals.append(str(r.get("h_nnz")))
            if "scip" in solvers:
                vals.append(str(r.get("sc_nnz")))
            vals.append(f"+{delta}")
            print("| " + " | ".join(vals) + " |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
