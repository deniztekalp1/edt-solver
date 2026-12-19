#!/usr/bin/env python3
"""PR-0 shadow cut lifecycle study runner over stage1_48.

Runs `edt-solver solve --shadow-cut-pool --deterministic --lp-iteration-limit 15000 --seed 42`
across the 48-model stratified panel, verifies bit-identity against a baseline CSV if provided,
and summarizes the 7 shadow cut reuse economics questions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import pathlib
import statistics
import subprocess
import tempfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[3]
ORDER_JSON = ROOT / "benchmarks" / "studies" / "tier2_stratified_order.json"
CACHE_DIR = ROOT / "benchmarks" / "cache" / "instances"
DEFAULT_BIN = ROOT / "target" / "release" / "edt-solver"


def find_mps(name: str) -> pathlib.Path:
    for ext in (".mps.gz", ".mps"):
        cand = CACHE_DIR / f"{name}{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"missing cached MPS for {name} in {CACHE_DIR}")


def run_one(
    solver_bin: pathlib.Path,
    name: str,
    lp_iter_limit: int,
    seed: int,
    timeout_s: float,
) -> dict[str, Any]:
    mps = find_mps(name)
    with tempfile.TemporaryDirectory(prefix=f"shadow_{name}_") as td:
        json_out = pathlib.Path(td) / "stats.json"
        cmd = [
            str(solver_bin),
            "solve",
            str(mps),
            "--shadow-cut-pool",
            "--deterministic",
            "--lp-iteration-limit",
            str(lp_iter_limit),
            "--seed",
            str(seed),
            "--quiet",
            "--json-out",
            str(json_out),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"instance": name, "error": f"timeout>{timeout_s}s"}
        if not json_out.exists():
            return {
                "instance": name,
                "error": f"exit={proc.returncode} stderr={proc.stderr.strip()[:200]}",
            }
        data = json.loads(json_out.read_text(encoding="utf-8"))
        data["_exit_code"] = proc.returncode
        return data


def aggregate_and_print(
    results: list[dict[str, Any]],
    baseline_rows: dict[str, dict[str, str]],
) -> dict[str, Any]:
    ok = [r for r in results if "error" not in r]
    errs = [r for r in results if "error" in r]
    print(f"Completed: {len(ok)}/{len(results)} (errors/timeouts={len(errs)})")
    for e in errs:
        print(f"  WARN {e['instance']}: {e['error']}")

    mismatches = 0
    for r in ok:
        inst = r["instance"]
        if inst not in baseline_rows:
            continue
        b = baseline_rows[inst]
        if (
            str(r["nodes"]) != b.get("nodes", "")
            or str(r["lp_iters"]) != b.get("lp_iters", "")
            or str(r["cuts_applied"]) != b.get("cuts_applied", "")
        ):
            mismatches += 1
            print(
                f"  PARITY MISMATCH {inst}: nodes={r['nodes']} vs {b.get('nodes')}, "
                f"lp_iters={r['lp_iters']} vs {b.get('lp_iters')}, "
                f"cuts={r['cuts_applied']} vs {b.get('cuts_applied')}"
            )
    if baseline_rows:
        print(f"Bit-identity vs baseline (shadow ON vs OFF): {len(ok) - mismatches}/{len(ok)} exact matches")

    tot_unsel = tot_ret = tot_dedup = tot_cap = 0
    tot_reused = tot_reused_ret = tot_reused_unsel = 0
    tot_verts = tot_scan_nnz = 0
    tot_scan_s = tot_wall_s = 0.0
    tot_probes = tot_probes_gain = tot_probes_infeas = 0
    probe_gains: list[float] = []
    probe_iters: list[float] = []
    p50s: list[int] = []
    p90s: list[int] = []
    dmaxs: list[int] = []
    peak_cuts_list: list[int] = []
    peak_nnz_list: list[int] = []
    k80_list: list[int] = []
    k95_list: list[int] = []
    densities: list[float] = []

    depth_agg: dict[str, dict[str, float]] = {}
    fam_agg: dict[str, dict[str, float]] = {}
    sim_epoch_agg: dict[str, int] = {}

    for r in ok:
        tot_wall_s += float(r.get("wall_time_s", 0.0))
        sh = r.get("telemetry", {}).get("shadow_cuts")
        if not sh:
            continue
        tot_unsel += sh["stored_unselected"]
        tot_ret += sh["stored_retired"]
        tot_dedup += sh["dedup_dropped"]
        tot_cap += sh["cap_dropped"]
        tot_reused += sh["reused_distinct_total"]
        tot_reused_ret += sh["reused_distinct_retired"]
        tot_reused_unsel += sh["reused_distinct_unselected"]
        tot_verts += sh["vertices_scanned"]
        tot_scan_nnz += sh["scan_nnz_touched"]
        tot_scan_s += sh["scan_time_s"]
        tot_probes += sh["isolated_probes"]
        tot_probes_gain += sh["isolated_probes_with_gain"]
        tot_probes_infeas += sh["isolated_probes_infeasible"]
        if sh["isolated_probes"] > 0:
            probe_gains.append(sh["isolated_mean_bound_gain"])
            probe_iters.append(sh["isolated_mean_probe_iters"])
        if sh["reuse_dist_p50"] is not None:
            p50s.append(sh["reuse_dist_p50"])
        if sh["reuse_dist_p90"] is not None:
            p90s.append(sh["reuse_dist_p90"])
        if sh["reuse_dist_max"] is not None:
            dmaxs.append(sh["reuse_dist_max"])
        if sh["peak_cuts"] > 0:
            peak_cuts_list.append(sh["peak_cuts"])
            peak_nnz_list.append(sh["peak_nnz"])
            densities.append(sh["mean_density_nnz"])
        if sh["cuts_for_80pct_viols"] > 0:
            k80_list.append(sh["cuts_for_80pct_viols"])
            k95_list.append(sh["cuts_for_95pct_viols"])

        for dk, dv in sh.get("by_depth", {}).items():
            d = depth_agg.setdefault(
                dk,
                {"verts": 0.0, "verts_viol": 0.0, "viols": 0.0, "eff_sum": 0.0},
            )
            d["verts"] += dv["vertices_scanned"]
            d["verts_viol"] += dv["vertices_with_viol"]
            d["viols"] += dv["total_viols"]
            d["eff_sum"] += dv["mean_max_efficacy"] * dv["vertices_with_viol"]

        for fk, fv in sh.get("by_family", {}).items():
            f = fam_agg.setdefault(
                fk,
                {
                    "stored": 0.0,
                    "reused": 0.0,
                    "viols": 0.0,
                    "nnz_sum": 0.0,
                    "eff_sum": 0.0,
                },
            )
            f["stored"] += fv["stored"]
            f["reused"] += fv["reused_distinct"]
            f["viols"] += fv["total_viols"]
            f["nnz_sum"] += fv["mean_nnz"] * fv["stored"]
            f["eff_sum"] += fv["mean_efficacy"] * fv["total_viols"]

        for ek, ev in sh.get("simulated_epoch_changes", {}).items():
            sim_epoch_agg[ek] = sim_epoch_agg.get(ek, 0) + int(ev)

    tot_stored = tot_unsel + tot_ret
    print("\n=== PR-0 Shadow Cut Lifecycle Aggregate (stage1_48) ===")
    print(
        f"Stored cuts: total={tot_stored} (unselected={tot_unsel}, retired={tot_ret}, "
        f"dedup_dropped={tot_dedup}, cap_dropped={tot_cap})"
    )
    ret_rate = (100.0 * tot_reused_ret / tot_ret) if tot_ret else 0.0
    unsel_rate = (100.0 * tot_reused_unsel / tot_unsel) if tot_unsel else 0.0
    tot_rate = (100.0 * tot_reused / tot_stored) if tot_stored else 0.0
    print(
        f"Distinct reused: total={tot_reused}/{tot_stored} ({tot_rate:.1f}%) | "
        f"retired={tot_reused_ret}/{tot_ret} ({ret_rate:.1f}%) | "
        f"unselected={tot_reused_unsel}/{tot_unsel} ({unsel_rate:.1f}%)"
    )
    if peak_cuts_list:
        print(
            f"Pool size (active models={len(peak_cuts_list)}): "
            f"peak_cuts median={statistics.median(peak_cuts_list):.0f} max={max(peak_cuts_list)} | "
            f"peak_nnz median={statistics.median(peak_nnz_list):.0f} max={max(peak_nnz_list)} | "
            f"mean_nnz/cut median={statistics.median(densities):.1f}"
        )
    if k80_list:
        print(
            f"Concentration (models with reuse={len(k80_list)}): "
            f"80% viols median={statistics.median(k80_list):.0f} max={max(k80_list)} | "
            f"95% viols median={statistics.median(k95_list):.0f} max={max(k95_list)}"
        )
    if p50s:
        print(
            f"Reuse distance (steps): median(p50)={statistics.median(p50s):.1f} | "
            f"median(p90)={statistics.median(p90s):.1f} | max={max(dmaxs)}"
        )
    scan_pct = (100.0 * tot_scan_s / tot_wall_s) if tot_wall_s > 0 else 0.0
    print(
        f"Scan cost: vertices={tot_verts} | nnz_touched={tot_scan_nnz:,} | "
        f"scan_time={tot_scan_s:.3f}s ({scan_pct:.2f}% of {tot_wall_s:.2f}s wall)"
    )
    gain_pct = (100.0 * tot_probes_gain / tot_probes) if tot_probes else 0.0
    print(
        f"Isolated LP probes: total={tot_probes} | with_gain={tot_probes_gain} ({gain_pct:.1f}%) | "
        f"infeasible={tot_probes_infeas} | "
        f"median_mean_gain={statistics.median(probe_gains) if probe_gains else 0.0:.4g} | "
        f"median_probe_iters={statistics.median(probe_iters) if probe_iters else 0.0:.1f}"
    )
    print(f"Simulated LP epoch triggers (tree nodes): {dict(sorted(sim_epoch_agg.items()))}")

    print("\nBy depth bucket:")
    for dk in ("root", "depth_1_2", "depth_3_6", "depth_7_12", "depth_13_plus"):
        if dk not in depth_agg:
            continue
        d = depth_agg[dk]
        hit = (100.0 * d["verts_viol"] / d["verts"]) if d["verts"] else 0.0
        eff = (d["eff_sum"] / d["verts_viol"]) if d["verts_viol"] else 0.0
        print(
            f"  {dk:14s}: verts={int(d['verts']):5d} | hit={int(d['verts_viol']):5d} ({hit:5.1f}%) | "
            f"viols={int(d['viols']):8d} | mean_max_eff={eff:.4f}"
        )

    print("\nBy cut family:")
    for fk, f in sorted(fam_agg.items(), key=lambda kv: -kv[1]["viols"]):
        rate = (100.0 * f["reused"] / f["stored"]) if f["stored"] else 0.0
        mnnz = (f["nnz_sum"] / f["stored"]) if f["stored"] else 0.0
        meff = (f["eff_sum"] / f["viols"]) if f["viols"] else 0.0
        print(
            f"  {fk:16s}: stored={int(f['stored']):6d} | reused={int(f['reused']):5d} ({rate:5.1f}%) | "
            f"viols={int(f['viols']):8d} | mean_nnz={mnnz:6.1f} | mean_eff={meff:.4f}"
        )

    return {
        "completed": len(ok),
        "errors": len(errs),
        "parity_mismatches": mismatches,
        "stored_total": tot_stored,
        "stored_unselected": tot_unsel,
        "stored_retired": tot_ret,
        "reused_distinct_total": tot_reused,
        "reused_distinct_retired": tot_reused_ret,
        "reused_distinct_unselected": tot_reused_unsel,
        "scan_time_s": tot_scan_s,
        "wall_time_s": tot_wall_s,
        "isolated_probes": tot_probes,
        "isolated_probes_with_gain": tot_probes_gain,
        "isolated_probes_infeasible": tot_probes_infeas,
        "simulated_epoch_changes": sim_epoch_agg,
        "by_depth": depth_agg,
        "by_family": fam_agg,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver-bin", type=pathlib.Path, default=DEFAULT_BIN)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--lp-iteration-limit", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--baseline-csv", type=pathlib.Path, default=None)
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=ROOT / "benchmarks" / "studies" / "shadow_cut_pool" / "data",
    )
    args = ap.parse_args()

    order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    instances: list[str] = order["stage1_48"]
    baseline_rows: dict[str, dict[str, str]] = {}
    if args.baseline_csv and args.baseline_csv.exists():
        with args.baseline_csv.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                baseline_rows[row["instance"]] = row

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {
            ex.submit(
                run_one,
                args.solver_bin,
                inst,
                args.lp_iteration_limit,
                args.seed,
                args.timeout,
            ): inst
            for inst in instances
        }
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: instances.index(r["instance"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shadow_stage1_48_raw.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    csv_path = args.out_dir / "shadow_stage1_48.csv"
    fields = [
        "instance",
        "status",
        "nodes",
        "lp_iters",
        "cuts_applied",
        "wall_time_s",
        "stored_unselected",
        "stored_retired",
        "reused_total",
        "reused_retired",
        "peak_cuts",
        "peak_nnz",
        "cuts_for_80pct_viols",
        "reuse_dist_p50",
        "reuse_dist_p90",
        "scan_time_s",
        "isolated_probes",
        "isolated_probes_with_gain",
        "isolated_max_bound_gain",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in results:
            if "error" in r:
                w.writerow({"instance": r["instance"], "status": r["error"]})
                continue
            sh = r.get("telemetry", {}).get("shadow_cuts") or {}
            w.writerow(
                {
                    "instance": r["instance"],
                    "status": r.get("status"),
                    "nodes": r.get("nodes"),
                    "lp_iters": r.get("lp_iters"),
                    "cuts_applied": r.get("cuts_applied"),
                    "wall_time_s": f"{r.get('wall_time_s', 0.0):.4f}",
                    "stored_unselected": sh.get("stored_unselected", 0),
                    "stored_retired": sh.get("stored_retired", 0),
                    "reused_total": sh.get("reused_distinct_total", 0),
                    "reused_retired": sh.get("reused_distinct_retired", 0),
                    "peak_cuts": sh.get("peak_cuts", 0),
                    "peak_nnz": sh.get("peak_nnz", 0),
                    "cuts_for_80pct_viols": sh.get("cuts_for_80pct_viols", 0),
                    "reuse_dist_p50": sh.get("reuse_dist_p50", ""),
                    "reuse_dist_p90": sh.get("reuse_dist_p90", ""),
                    "scan_time_s": f"{sh.get('scan_time_s', 0.0):.4f}",
                    "isolated_probes": sh.get("isolated_probes", 0),
                    "isolated_probes_with_gain": sh.get("isolated_probes_with_gain", 0),
                    "isolated_max_bound_gain": f"{sh.get('isolated_max_bound_gain', 0.0):.6g}",
                }
            )
    summary = aggregate_and_print(results, baseline_rows)
    (args.out_dir / "shadow_stage1_48_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
