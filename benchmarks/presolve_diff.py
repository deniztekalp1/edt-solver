#!/usr/bin/env python3
"""Compare solver presolve + pre-cut root LP against HiGHS across a benchmark tier.

Usage:
    python3 benchmarks/presolve_diff.py --tier 2 --time-limit 1.5 --jobs 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import re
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

RE_ORIG = re.compile(r"MIP\s+\S+\s+has\s+(\d+)\s+rows;\s+(\d+)\s+cols;\s+(\d+)\s+nonzeros")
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
            if "Presolve: Optimal" in line or "Presolve: Infeasible" in line or "Presolve: Unbounded" in line:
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


def run_solver_root(mps: Path, time_limit: float) -> dict:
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
            "s_pre_s": phases.get("presolve_s", 0.0),
            "s_root_lp_s": phases.get("root_lp_s", 0.0),
            "s_pre_solved": s_pre_solved,
            "s_root_lp": s_root_lp,
            "s_dual": data.get("dual_bound"),
            "s_status": status,
            "s_passes": tel.get("presolve_passes") or {},
            "s_wall_s": wall,
        }


def eval_instance(mps: Path, time_limit: float) -> dict:
    inst = bench.instance_name(mps)
    s = run_solver_root(mps, time_limit)
    h = run_highs_root(mps, time_limit)
    return {"instance": inst, **s, **h}


def pct_removed(orig: int | None, red: int | None) -> float | None:
    if orig is None or red is None or orig == 0:
        return None
    return 100.0 * (orig - red) / orig


def main() -> int:
    parser = argparse.ArgumentParser(description="Diff solver presolve + root LP against HiGHS.")
    parser.add_argument("--tier", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--time-limit", type=float, default=1.5)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on instance count.")
    args = parser.parse_args()

    if args.tier == 0:
        instances = sorted(bench.FIXTURE_DIR.glob("*.mps")) + sorted(bench.REGRESSION_DIR.glob("*.mps"))
    else:
        instances = bench.fetch_tier(args.tier, jobs=max(2, args.jobs))
    if args.limit > 0:
        instances = instances[: args.limit]

    print(
        f"Presolve + Root-LP Diff on Tier {args.tier} ({len(instances)} instances) | "
        f"limit={args.time_limit}s | jobs={args.jobs}"
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda p: eval_instance(p, args.time_limit), instances))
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
        "s_orig_r",
        "s_orig_c",
        "s_orig_nz",
        "s_rows",
        "s_cols",
        "s_nnz",
        "h_rows",
        "h_cols",
        "h_nnz",
        "s_pre_s",
        "s_root_lp_s",
        "h_pre_s",
        "s_pre_solved",
        "h_pre_solved",
        "s_root_lp",
        "h_root_lp",
        "s_status",
        "h_status",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    s_ok = [r for r in rows if r.get("s_err") is None]
    h_ok = [r for r in rows if r.get("h_err") is None]
    both = [r for r in rows if r.get("s_err") is None and r.get("h_err") is None]

    # Aggregate pass telemetry
    pass_agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in s_ok:
        for pname, st in (r.get("s_passes") or {}).items():
            for k in ("calls", "bounds_tightened", "coeffs_tightened", "vars_substituted", "rows_removed", "nnz_delta", "time_s"):
                pass_agg[pname][k] += st.get(k, 0)

    print(f"\nCompleted in {total_wall:.1f}s | solver ok={len(s_ok)}/{len(rows)} | highs ok={len(h_ok)}/{len(rows)}")
    print(f"Saved CSV -> {csv_path}")

    print("\n### 1. Per-Pass Presolve Telemetry (sum across solver runs)")
    print("| Pass | Calls | Bounds | Coeffs | Subs | RowsRm | NnzDelta | Time |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pname, st in sorted(pass_agg.items(), key=lambda kv: -kv[1]["time_s"]):
        print(
            f"| `{pname}` | {int(st['calls'])} | {int(st['bounds_tightened'])} | "
            f"{int(st['coeffs_tightened'])} | {int(st['vars_substituted'])} | "
            f"{int(st['rows_removed'])} | {int(st['nnz_delta']):+d} | {st['time_s']:.3f}s |"
        )

    # Reduction distributions
    s_r_pct, s_c_pct, s_nz_pct = [], [], []
    h_r_pct, h_c_pct, h_nz_pct = [], [], []
    s_nz_grew = []
    lag_rows = []
    lp_same = lp_h_tighter = lp_s_tighter = lp_both = 0
    lp_diffs = []

    for r in both:
        sr = pct_removed(r["s_orig_r"], r["s_rows"])
        sc = pct_removed(r["s_orig_c"], r["s_cols"])
        sn = pct_removed(r["s_orig_nz"], r["s_nnz"])
        hr = pct_removed(r["h_orig_r"], r["h_rows"])
        hc = pct_removed(r["h_orig_c"], r["h_cols"])
        hn = pct_removed(r["h_orig_nz"], r["h_nnz"])
        if sr is not None:
            s_r_pct.append(sr)
        if sc is not None:
            s_c_pct.append(sc)
        if sn is not None:
            s_nz_pct.append(sn)
            if r["s_nnz"] is not None and r["s_orig_nz"] is not None and r["s_nnz"] > r["s_orig_nz"]:
                s_nz_grew.append((r["s_nnz"] - r["s_orig_nz"], r))
        if hr is not None:
            h_r_pct.append(hr)
        if hc is not None:
            h_c_pct.append(hc)
        if hn is not None:
            h_nz_pct.append(hn)

        if sc is not None and hc is not None and sn is not None and hn is not None:
            lag = (hc - sc) + (hn - sn)
            lag_rows.append((lag, hc - sc, hn - sn, (hr or 0.0) - (sr or 0.0), r))

        if r["s_root_lp"] is not None and r["h_root_lp"] is not None:
            lp_both += 1
            slp, hlp = r["s_root_lp"], r["h_root_lp"]
            scale = max(1.0, abs(slp), abs(hlp))
            rel = (hlp - slp) / scale
            if abs(rel) <= 1e-4:
                lp_same += 1
            elif rel > 1e-4:
                lp_h_tighter += 1
                lp_diffs.append((rel, r))
            else:
                lp_s_tighter += 1

    print("\n### 2. Aggregate Matrix Shrinkage (solver vs HiGHS)")
    print("| Metric | solver | HiGHS |")
    print("| :--- | ---: | ---: |")
    print(f"| Presolve solved outright | {sum(1 for r in both if r['s_pre_solved'])} | {sum(1 for r in both if r['h_pre_solved'])} |")
    print(f"| Mean rows removed | {statistics.mean(s_r_pct):.1f}% | {statistics.mean(h_r_pct):.1f}% |")
    print(f"| Median rows removed | {statistics.median(s_r_pct):.1f}% | {statistics.median(h_r_pct):.1f}% |")
    print(f"| Mean cols removed | {statistics.mean(s_c_pct):.1f}% | {statistics.mean(h_c_pct):.1f}% |")
    print(f"| Median cols removed | {statistics.median(s_c_pct):.1f}% | {statistics.median(h_c_pct):.1f}% |")
    print(f"| Mean nnz removed | {statistics.mean(s_nz_pct):.1f}% | {statistics.mean(h_nz_pct):.1f}% |")
    print(f"| Median nnz removed | {statistics.median(s_nz_pct):.1f}% | {statistics.median(h_nz_pct):.1f}% |")
    print(f"| Total presolve time | {sum(r['s_pre_s'] for r in both):.2f}s | {sum(r['h_pre_s'] for r in both):.2f}s |")
    print(f"| Instances where solver increased nnz | {len(s_nz_grew)} | - |")

    print(
        f"\n### 3. Pre-Cut Root LP Bound (both solved={lp_both}/{len(both)})"
        f"\n- Matched (within 1e-4 rel): {lp_same}"
        f"\n- HiGHS strictly tighter: {lp_h_tighter}"
        f"\n- solver strictly tighter: {lp_s_tighter}"
    )

    print("\n### 4. Top 15 Matrix Reduction Gaps (HiGHS removed far more than solver)")
    print("| Instance | Orig (R, C, NNZ) | solver (R, C, NNZ) | HiGHS (R, C, NNZ) | dCol% | dNnz% |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, dc, dn, _, r in sorted(lag_rows, key=lambda x: -x[0])[:15]:
        print(
            f"| `{r['instance']}` | ({r['s_orig_r']},{r['s_orig_c']},{r['s_orig_nz']}) | "
            f"({r['s_rows']},{r['s_cols']},{r['s_nnz']}) | ({r['h_rows']},{r['h_cols']},{r['h_nnz']}) | "
            f"+{dc:.1f}% | +{dn:.1f}% |"
        )

    print("\n### 5. Top 15 Pre-Cut Root LP Gaps (HiGHS tighter than solver)")
    print("| Instance | solver LP | HiGHS LP | RelDiff | solver NNZ | HiGHS NNZ |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for rel, r in sorted(lp_diffs, key=lambda x: -x[0])[:15]:
        print(
            f"| `{r['instance']}` | {r['s_root_lp']:.4g} | {r['h_root_lp']:.4g} | "
            f"{rel * 100:.2f}% | {r['s_nnz']} | {r['h_nnz']} |"
        )

    if s_nz_grew:
        print("\n### 6. Top 10 Instances Where solver Presolve Increased NNZ (Fill-In)")
        print("| Instance | Orig NNZ | solver NNZ | HiGHS NNZ | Delta NNZ |")
        print("| :--- | ---: | ---: | ---: | ---: |")
        for delta, r in sorted(s_nz_grew, key=lambda x: -x[0])[:10]:
            print(
                f"| `{r['instance']}` | {r['s_orig_nz']} | {r['s_nnz']} | {r['h_nnz']} | +{delta} |"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
