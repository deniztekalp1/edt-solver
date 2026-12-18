#!/usr/bin/env python3
"""Controlled A/B ablation & subsystem telemetry runner for `solver`.

Runs the solver binary on Tier 1 (or Tier 0) in baseline configuration, collects
exclusive phase timings and per-cut / per-heuristic telemetry, then optionally
evaluates leave-one-out `--disable <component>` configurations under identical
budget, seed, and MIPLIB solchecker + `.solu` verification.

Also supports `--fast-gate` mode, which delegates leave-one-out component
screening directly to `gate.py stage1` (`stage1_48` deterministic fixed-work
gate with paired deltas and PASS/REJECT verdicts).

Examples:
    python3 benchmarks/ablate.py --tier 1 --time-limit 5 --jobs 2 \\
        --components cmir,flow_cover,knapsack_cover,zero_half,gmi

    python3 benchmarks/ablate.py --fast-gate --all-cuts --jobs 4 \\
        --baseline-csv benchmarks/results/latest/stage1_baseline.csv
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import gate  # noqa: E402

ALL_PRESOLVE = [
    "two_var_sub",
    "singleton_col",
    "implied_free",
    "parallel_cols",
    "dom_cols",
    "sparsify",
    "row_enum",
    "cliques",
    "gf2",
    "probing",
    "integer_div",
    "implications",
]
ALL_CUTS = [
    "cmir",
    "flow_cover",
    "knapsack_cover",
    "zero_half",
    "mcf_cuts",
    "gmi",
    "clique_cuts",
    "implied_bound_cuts",
]
ALL_HEURISTICS = [
    "rounding",
    "diving",
    "feas_jump",
    "local_mip",
    "rens",
    "rins_dive",
    "rins_submip",
    "polish_1opt",
    "polish_2opt",
]
ALL_OTHER = [
    "symmetry",
    "restarts",
    "lattice",
    "barrier",
]
ALL_COMPONENTS = ALL_PRESOLVE + ALL_CUTS + ALL_HEURISTICS + ALL_OTHER


def run_one(
    mps: Path,
    time_limit: float,
    seed: int,
    disable: str | None,
    deterministic: bool,
    node_limit: int | None,
    lp_iter_limit: int | None,
    solu_map: dict[str, bench.SoluEntry],
    *,
    solver_bin: Path | None = None,
) -> dict:
    bin_path = solver_bin if solver_bin is not None else bench.RUST_SOLVER_BIN
    inst = bench.instance_name(mps)
    with tempfile.TemporaryDirectory(prefix="ablate_") as td:
        wd = Path(td)
        sol_path = wd / "solver.sol"
        json_path = wd / "solver.json"
        cmd = [
            str(bin_path),
            "solve",
            str(mps),
            "--time-limit",
            str(time_limit),
            "--threads",
            "1",
            "--seed",
            str(seed),
            "--sol-out",
            str(sol_path),
            "--json-out",
            str(json_path),
            "--quiet",
        ]
        if disable:
            cmd += ["--disable", disable]
        if deterministic:
            cmd.append("--deterministic")
        if node_limit is not None:
            cmd += ["--node-limit", str(node_limit)]
        if lp_iter_limit is not None:
            cmd += ["--lp-iteration-limit", str(lp_iter_limit)]

        t0 = time.perf_counter()
        watchdog = max(time_limit + 30.0, 35.0)
        try:
            proc = subprocess.run(
                cmd, cwd=wd, capture_output=True, text=True, check=False, timeout=watchdog
            )
        except subprocess.TimeoutExpired:
            return {
                "instance": inst,
                "status": "TIMEOUT",
                "wall_time_s": time.perf_counter() - t0,
                "failed": True,
                "errors": [f"watchdog timeout ({watchdog}s)"],
            }
        elapsed = time.perf_counter() - t0
        if not json_path.exists():
            return {
                "instance": inst,
                "status": "ERROR",
                "wall_time_s": elapsed,
                "failed": True,
                "errors": [f"exit={proc.returncode} {proc.stderr.strip()}"],
            }

        data = json.loads(json_path.read_text())
        status = data.get("status", "UNKNOWN")
        primal = data.get("primal_bound")
        dual = data.get("dual_bound")
        errors: list[str] = []
        has_sol = sol_path.exists() and sol_path.stat().st_size > 0
        if has_sol:
            check_ok, sc_ok, v_errs = bench.verify_solution_files(
                mps, sol_path, solver_bin=bin_path
            )
            errors.extend(v_errs)
            if not check_ok or sc_ok is False:
                errors.append("verification_failed")
        solu_ok, s_errs = bench.check_solu_consistency(
            status, primal, dual, solu_map.get(inst), has_sol=has_sol
        )
        errors.extend(s_errs)
        failed = (not solu_ok) or bool(errors)

        gap_pct = data.get("gap_pct")
        if status in ("OPTIMAL", "INFEASIBLE") and not failed:
            gap_pct = 0.0

        return {
            "instance": inst,
            "status": status,
            "primal": primal,
            "dual": dual,
            "gap_pct": gap_pct,
            "pdi": data.get("primal_dual_integral", 0.0),
            "nodes": data.get("nodes", 0),
            "lp_iters": data.get("lp_iters", 0),
            "cuts_applied": data.get("cuts_applied", 0),
            "wall_time_s": elapsed,
            "phases": data.get("phases") or {},
            "telemetry": data.get("telemetry") or {},
            "failed": failed,
            "errors": errors,
        }


def run_config(
    instances: list[Path],
    time_limit: float,
    jobs: int,
    seed: int,
    disable: str | None,
    deterministic: bool,
    node_limit: int | None,
    lp_iter_limit: int | None,
    solu_map: dict[str, bench.SoluEntry],
    *,
    solver_bin: Path | None = None,
) -> list[dict]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [
            pool.submit(
                run_one,
                mps,
                time_limit,
                seed,
                disable,
                deterministic,
                node_limit,
                lp_iter_limit,
                solu_map,
                solver_bin=solver_bin,
            )
            for mps in instances
        ]
        return [f.result() for f in futs]


SOLVED_STATUSES = frozenset({"OPTIMAL", "INFEASIBLE", "UNBOUNDED"})


def is_solved_row(row: dict) -> bool:
    return (not row.get("failed", False)) and row.get("status") in SOLVED_STATUSES


def evaluate_deletion_guard(base_rows: list[dict], ablated_rows: list[dict]) -> dict:
    """Checks whether disabling a component causes any solved -> unsolved transition."""
    base_by = {r["instance"]: r for r in base_rows}
    abl_by = {r["instance"]: r for r in ablated_rows}
    common = sorted(set(base_by) & set(abl_by))
    solved_to_unsolved: list[str] = []
    unsolved_to_solved: list[str] = []
    failures: list[str] = []
    for inst in common:
        b = base_by[inst]
        a = abl_by[inst]
        if a.get("failed"):
            failures.append(inst)
        b_ok = is_solved_row(b)
        a_ok = is_solved_row(a)
        if b_ok and not a_ok:
            solved_to_unsolved.append(inst)
        elif (not b_ok) and a_ok:
            unsolved_to_solved.append(inst)
    return {
        "n": len(common),
        "base_solved": sum(1 for inst in common if is_solved_row(base_by[inst])),
        "ablated_solved": sum(1 for inst in common if is_solved_row(abl_by[inst])),
        "solved_to_unsolved": solved_to_unsolved,
        "unsolved_to_solved": unsolved_to_solved,
        "failures": failures,
        "blocked": bool(solved_to_unsolved or failures),
    }


def summarize(rows: list[dict], time_limit: float) -> dict:
    solved = sum(
        1 for r in rows if (not r["failed"]) and r["status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")
    )
    failures = sum(1 for r in rows if r["failed"])
    primals = sum(1 for r in rows if r.get("primal") is not None)
    times = [
        min(r["wall_time_s"], time_limit)
        if (not r["failed"]) and r["status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")
        else time_limit
        for r in rows
    ]
    sgm = bench.shifted_geom_mean(times, shift=10.0)
    unsolved_gaps = [
        r["gap_pct"]
        for r in rows
        if r["status"] not in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") and r.get("gap_pct") is not None
    ]
    mean_gap = sum(unsolved_gaps) / len(unsolved_gaps) if unsolved_gaps else 0.0
    mean_pdi = sum(r.get("pdi", 0.0) for r in rows) / max(len(rows), 1)
    total_nodes = sum(r.get("nodes", 0) for r in rows)
    total_iters = sum(r.get("lp_iters", 0) for r in rows)
    return {
        "n": len(rows),
        "solved": solved,
        "failures": failures,
        "primals": primals,
        "sgm": sgm,
        "mean_gap": mean_gap,
        "mean_pdi": mean_pdi,
        "nodes": total_nodes,
        "lp_iters": total_iters,
    }


def print_baseline_telemetry(rows: list[dict]) -> None:
    phases_sum: dict[str, float] = defaultdict(float)
    cuts_agg: dict[str, dict[str, float]] = defaultdict(lambda: {"gen": 0, "app": 0, "t": 0.0})
    heur_agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "feas": 0, "imp": 0, "t": 0.0}
    )

    for r in rows:
        for k, v in (r.get("phases") or {}).items():
            if isinstance(v, (int, float)):
                phases_sum[k] += float(v)
        tel = r.get("telemetry") or {}
        for fam, st in (tel.get("cuts_by_family") or {}).items():
            cuts_agg[fam]["gen"] += int(st.get("generated", 0))
            cuts_agg[fam]["app"] += int(st.get("applied", 0))
            cuts_agg[fam]["t"] += float(st.get("time_s", 0.0))
        for hname, st in (tel.get("heuristics") or {}).items():
            heur_agg[hname]["calls"] += int(st.get("calls", 0))
            heur_agg[hname]["feas"] += int(st.get("feasible", 0))
            heur_agg[hname]["imp"] += int(st.get("improved", 0))
            heur_agg[hname]["t"] += float(st.get("time_s", 0.0))

    print("\n### Baseline Exclusive Phase Timings (sum across instances)")
    print("| Phase | Total Time |")
    print("| :--- | ---: |")
    for k in ("parse_s", "presolve_s", "root_lp_s", "cuts_s", "heuristics_s", "search_s"):
        print(f"| `{k}` | {phases_sum.get(k, 0.0):.3f}s |")

    print("\n### Baseline Cut-Family Telemetry")
    print("| Family | Generated | Applied | Time |")
    print("| :--- | ---: | ---: | ---: |")
    for fam in sorted(cuts_agg):
        c = cuts_agg[fam]
        print(f"| `{fam}` | {int(c['gen'])} | {int(c['app'])} | {c['t']:.3f}s |")

    print("\n### Baseline Heuristic Telemetry")
    print("| Heuristic | Calls | Feasible | Improved | Time |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for h in sorted(heur_agg):
        s = heur_agg[h]
        print(f"| `{h}` | {int(s['calls'])} | {int(s['feas'])} | {int(s['imp'])} | {s['t']:.3f}s |")


def collect_components(args: argparse.Namespace) -> list[str]:
    comps: list[str] = []
    if args.components:
        comps.extend(c.strip() for c in args.components.split(",") if c.strip())
    if args.all_presolve:
        comps.extend(ALL_PRESOLVE)
    if args.all_cuts:
        comps.extend(ALL_CUTS)
    if args.all_heuristics:
        comps.extend(ALL_HEURISTICS)
    if args.all_other:
        comps.extend(ALL_OTHER)
    if args.all_components:
        comps.extend(ALL_COMPONENTS)
    return list(dict.fromkeys(comps))


def run_fast_gate_ablation(args: argparse.Namespace, comps: list[str]) -> int:
    """Delegates leave-one-out ablation cleanly to `gate.py stage1` (`stage1_48`)."""
    order_data = gate.load_stratified_order(args.order_json)
    names = (
        order_data["order_240"][: args.n]
        if args.n is not None
        else list(order_data["stage1_48"])
    )
    solver_bin = args.solver_bin if args.solver_bin is not None else gate.DEV_OPT_BIN
    lp_limit = (
        args.lp_iteration_limit
        if args.lp_iteration_limit is not None
        else gate.STAGE1_DEFAULT_LP_ITERATION_LIMIT
    )
    tl = args.time_limit if args.time_limit is not None else 3.0

    print(
        f"Fast-Gate Ablation (Stage 1) | n={len(names)} | lp_iters={lp_limit} | "
        f"tl={tl}s | seed={args.seed} | jobs={args.jobs} | bin={solver_bin}"
    )

    if args.baseline_csv is not None:
        base_map = gate.load_solver_results_csv(args.baseline_csv, solver_name=bench.RUST_SOLVER_NAME)
        print(f"Loaded cached Stage 1 baseline ({len(base_map)} rows) from {args.baseline_csv}")
    else:
        base_results = gate.run_stage1_instances(
            names,
            solver_bin,
            time_limit=tl,
            lp_iteration_limit=lp_limit,
            seed=args.seed,
            jobs=args.jobs,
            disable=None,
        )
        base_map = {r.instance: r for r in base_results}

    any_fail = any(gate._is_failed(base_map[n]) for n in names if n in base_map)
    print("\n### Stage 1 Leave-One-Out Fast-Gate Ablation (`- component` vs baseline)")
    print(
        "| Disabled Component | Fail | dSolved | dFeas | Common Gap Delta | Presolve | Nodes SGM | Imp / Reg | Gate Verdict |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")

    for comp in comps:
        cand_results = gate.run_stage1_instances(
            names,
            solver_bin,
            time_limit=tl,
            lp_iteration_limit=lp_limit,
            seed=args.seed,
            jobs=args.jobs,
            disable=comp,
        )
        cand_map = {r.instance: r for r in cand_results}
        rep = gate.evaluate_stage1_verdict(base_map, cand_map, instances=names)
        any_fail = any_fail or (rep["candidate_failures"] > 0)
        cg = (
            f"{rep['common_gap_delta_pp']:+.2f}pp"
            if rep["common_gap_delta_pp"] is not None
            else "—"
        )
        print(
            f"| `- {comp}` | {rep['candidate_failures']} | {rep['solved_delta']:+d} | "
            f"{rep['feasible_delta']:+d} | {cg} | {rep['presolve_ratio']:.3f}x | "
            f"{rep['nodes_sgm_ratio']:.3f}x | {rep['improved_count']} / {rep['regressed_count']} | "
            f"**{rep['verdict']}** |"
        )

    return 1 if any_fail else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--node-limit", type=int, default=None)
    parser.add_argument("--lp-iteration-limit", type=int, default=None)
    parser.add_argument("--solver-bin", type=Path, default=None)
    parser.add_argument("--components", type=str, default="")
    parser.add_argument("--all-cuts", action="store_true")
    parser.add_argument("--all-heuristics", action="store_true")
    parser.add_argument("--all-presolve", action="store_true")
    parser.add_argument("--all-other", action="store_true")
    parser.add_argument("--all-components", action="store_true")
    parser.add_argument(
        "--fast-gate",
        action="store_true",
        help="Run leave-one-out ablation via `gate.py stage1` (`stage1_48` deterministic fixed-work gate).",
    )
    parser.add_argument(
        "--deletion-guard",
        action="store_true",
        help="Run local leave-one-out deletion guard (blocks removal on any solved -> unsolved transition; defaults to Tier 2, 10s).",
    )
    parser.add_argument(
        "--instances",
        type=str,
        default="",
        help="Optional comma-separated instance names (from Tier 2 cache) to run instead of full tier.",
    )
    parser.add_argument("--baseline-csv", type=Path, default=None)
    parser.add_argument("--order-json", type=Path, default=gate.STRATIFIED_ORDER_PATH)
    parser.add_argument("--n", type=int, default=None)
    args = parser.parse_args(argv)

    if args.solver_bin is not None:
        args.solver_bin = args.solver_bin.resolve()
    comps = collect_components(args)
    if args.fast_gate:
        return run_fast_gate_ablation(args, comps)

    eff_tier = 2 if (args.deletion_guard and args.tier == 1 and not args.instances) else args.tier
    time_limit = args.time_limit if args.time_limit is not None else (10.0 if args.deletion_guard else 5.0)
    solu_map = bench.parse_solu(bench.SOLU_FILE)
    if args.instances.strip():
        inst_names = [t.strip() for t in args.instances.split(",") if t.strip()]
        instances = []
        for raw in inst_names:
            fname = raw if raw.endswith((".mps", ".mps.gz")) else f"{raw}.mps.gz"
            p = bench.CACHE_DIR / fname
            if not p.exists():
                p = bench.CACHE_DIR / raw
            if not p.exists():
                raise SystemExit(f"error: cached instance not found: {raw}")
            instances.append(p)
    elif eff_tier == 0 and bench.TIER0_SOLU_FILE.exists():
        solu_map.update(bench.parse_solu(bench.TIER0_SOLU_FILE))
        instances = sorted(bench.FIXTURE_DIR.glob("*.mps")) + sorted(bench.REGRESSION_DIR.glob("*.mps"))
    else:
        instances = bench.fetch_tier(eff_tier, jobs=max(2, args.jobs))
        if args.n is not None and args.n > 0:
            instances = instances[: args.n]

    print(
        f"Ablation on Tier {eff_tier} ({len(instances)} instances) | limit={time_limit}s | "
        f"det={args.deterministic} | nodes={args.node_limit} | iters={args.lp_iteration_limit} | jobs={args.jobs}"
    )

    base_rows = run_config(
        instances,
        time_limit,
        args.jobs,
        args.seed,
        None,
        args.deterministic,
        args.node_limit,
        args.lp_iteration_limit,
        solu_map,
        solver_bin=args.solver_bin,
    )
    base = summarize(base_rows, time_limit)
    print_baseline_telemetry(base_rows)

    if args.deletion_guard:
        print("\n### Deletion Guard Results (blocks on any solved -> unsolved transition)")
        print("| Component | Base Solved | Ablated Solved | Lost Proofs | Gained | Verdict |")
        print("| :--- | ---: | ---: | :--- | :--- | :--- |")
        any_blocked = base["failures"] > 0
        for comp in comps:
            rows = run_config(
                instances,
                time_limit,
                args.jobs,
                args.seed,
                comp,
                args.deterministic,
                args.node_limit,
                args.lp_iteration_limit,
                solu_map,
                solver_bin=args.solver_bin,
            )
            rep = evaluate_deletion_guard(base_rows, rows)
            any_blocked = any_blocked or rep["blocked"]
            verdict = "BLOCKED" if rep["blocked"] else "PASS"
            lost = ", ".join(rep["solved_to_unsolved"]) or "—"
            gained = ", ".join(rep["unsolved_to_solved"]) or "—"
            print(
                f"| `{comp}` | {rep['base_solved']}/{rep['n']} | "
                f"{rep['ablated_solved']}/{rep['n']} | {lost} | {gained} | **{verdict}** |"
            )
        return 2 if any_blocked else 0

    print("\n### Leave-One-Out Ablation Results")
    print("| Config | Solved | Fail | Primals | SGM Time | Mean Gap | Mean PDI | Nodes |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| **baseline** | {base['solved']}/{base['n']} | {base['failures']} | "
        f"{base['primals']}/{base['n']} | {base['sgm']:.3f}s | {base['mean_gap']:.2f}% | "
        f"{base['mean_pdi']:.3f} | {base['nodes']} |"
    )

    any_fail = base["failures"] > 0
    for comp in comps:
        rows = run_config(
            instances,
            time_limit,
            args.jobs,
            args.seed,
            comp,
            args.deterministic,
            args.node_limit,
            args.lp_iteration_limit,
            solu_map,
            solver_bin=args.solver_bin,
        )
        s = summarize(rows, time_limit)
        any_fail = any_fail or (s["failures"] > 0)
        d_gap = s["mean_gap"] - base["mean_gap"]
        d_pdi = s["mean_pdi"] - base["mean_pdi"]
        print(
            f"| `- {comp}` | {s['solved']}/{s['n']} | {s['failures']} | "
            f"{s['primals']}/{s['n']} | {s['sgm']:.3f}s | {s['mean_gap']:.2f}% ({d_gap:+.2f}) | "
            f"{s['mean_pdi']:.3f} ({d_pdi:+.3f}) | {s['nodes']} |"
        )

    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
