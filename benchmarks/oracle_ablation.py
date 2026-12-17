#!/usr/bin/env python3
"""Portfolio oracle analysis and exact leave-one-out cut-family attribution.

Subcommands:
    portfolio     Compare 2+ solver configuration CSVs via Configuration Oracle, Primal Oracle,
                  Dual Oracle, Virtual-Best Primal+Dual, and Budget-Matched Realizable (T/K) Portfolio.
    cut-ablation  Compute exact leave-one-out marginal root-bound gain and wall-time cost per
                  cut family from baseline + per-family ablation CSVs (or run `--run` on small suites).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import e2e_diff  # noqa: E402

DEFAULT_CUT_FAMILIES = ("cmir", "flow_cover", "knapsack_cover", "zero_half", "gmi")


def load_config_map(
    csv_path: Path, solver_filter: str | None = bench.RUST_SOLVER_NAME
) -> dict[str, bench.RunResult]:
    """Loads a CSV into `{instance: RunResult}`, optionally filtering to a single solver column."""
    rows = e2e_diff.load_csv_results(csv_path)
    if solver_filter:
        if bench.is_rust_solver_name(solver_filter):
            filtered = [r for r in rows if bench.is_rust_solver_name(r.solver)]
        else:
            filtered = [r for r in rows if r.solver == solver_filter]
        if filtered:
            rows = filtered
    return {r.instance: r for r in rows}


def _load_incumbent_history(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Loads optional incumbent history JSON `{instance: [[time_s, primal], ...]}`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[tuple[float, float]]] = {}
    for inst, events in raw.items():
        pts: list[tuple[float, float]] = []
        for ev in events:
            if isinstance(ev, (list, tuple)) and len(ev) >= 2:
                pts.append((float(ev[0]), float(ev[1])))
            elif isinstance(ev, dict) and "time_s" in ev and "primal" in ev:
                pts.append((float(ev["time_s"]), float(ev["primal"])))
        pts.sort(key=lambda x: x[0])
        out[inst] = pts
    return out


def _summarize_single_config(
    name: str,
    insts: list[str],
    cmap: dict[str, bench.RunResult],
    time_limit: float,
) -> dict:
    rows = [cmap[i] for i in insts]
    solved = sum(1 for r in rows if e2e_diff.is_verified_solved(r))
    failures = sum(1 for r in rows if e2e_diff.is_failed(r))
    feas = sum(1 for r in rows if e2e_diff.has_feasible_or_proven(r))
    times = [
        min(r.wall_time_s, time_limit) if e2e_diff.is_verified_solved(r) else time_limit
        for r in rows
    ]
    unsolved_gaps = [
        r.gap_pct
        for r in rows
        if (not e2e_diff.is_verified_solved(r))
        and (not e2e_diff.is_failed(r))
        and r.gap_pct is not None
        and math.isfinite(r.gap_pct)
    ]
    pdis = [
        r.primal_dual_integral
        for r in rows
        if (not e2e_diff.is_failed(r))
        and r.primal_dual_integral is not None
        and math.isfinite(r.primal_dual_integral)
    ]
    return {
        "name": name,
        "instances": len(rows),
        "solved": solved,
        "failures": failures,
        "feasible_or_proven": feas,
        "sgm_time_s": round(bench.shifted_geom_mean(times, shift=10.0), 4),
        "mean_unsolved_gap_pct": round(statistics.mean(unsolved_gaps), 3) if unsolved_gaps else None,
        "unsolved_gap_n": len(unsolved_gaps),
        "mean_pdi": round(statistics.mean(pdis), 4) if pdis else None,
    }


def _config_rank_key(cname: str, r: bench.RunResult) -> tuple:
    solved = e2e_diff.is_verified_solved(r)
    gap = e2e_diff.effective_gap_pct(r)
    primal = r.primal if (r.primal is not None and math.isfinite(r.primal)) else math.inf
    dual = r.dual if (r.dual is not None and math.isfinite(r.dual)) else -math.inf
    return (
        0 if solved else 1,
        r.wall_time_s if solved else gap,
        primal,
        -dual,
        cname,
    )


def compute_portfolio_analysis(
    configs: dict[str, dict[str, bench.RunResult]],
    time_limit: float,
    budget_configs: dict[str, dict[str, bench.RunResult]] | None = None,
    incumbent_histories: dict[str, dict[str, list[tuple[float, float]]]] | None = None,
) -> dict:
    """Computes Config, Primal, Dual, Virtual-Best, and Realizable (T/K) Portfolio metrics."""
    if len(configs) < 2:
        raise ValueError("Portfolio analysis requires at least 2 solver configurations.")

    names = list(configs.keys())
    k = len(names)
    slice_budget = time_limit / float(k)

    all_inst_sets = [set(m.keys()) for m in configs.values()]
    common_insts = sorted(set.intersection(*all_inst_sets))
    union_count = len(set.union(*all_inst_sets))

    per_config = [
        _summarize_single_config(name, common_insts, configs[name], time_limit) for name in names
    ]

    # Oracle accumulators
    cfg_solved = 0
    cfg_feas = 0
    cfg_times: list[float] = []
    cfg_unsolved_gaps: list[float] = []
    cfg_winner_counts: dict[str, int] = {n: 0 for n in names}

    primal_oracle_feas = 0
    primal_oracle_checked = 0
    primal_oracle_proof_no_primal = 0
    primal_improved_vs_best_cfg = 0

    dual_oracle_finite = 0
    dual_improved_vs_best_cfg = 0

    vb_closed = 0
    vb_unsolved_gaps: list[float] = []

    # Budget-matched realizable T/K portfolio accumulators
    real_solved = 0
    real_feas = 0
    real_times: list[float] = []
    real_unsolved_gaps: list[float] = []
    real_mode = "budget_csvs" if budget_configs is not None else "simulated_time_slice"

    best_single = sorted(per_config, key=lambda d: (-d["solved"], d["sgm_time_s"], d["name"]))[0]
    best_single_name = best_single["name"]

    per_instance: list[dict] = []

    for inst in common_insts:
        valid = [
            (cname, configs[cname][inst])
            for cname in names
            if not e2e_diff.is_failed(configs[cname][inst])
        ]
        if not valid:
            cfg_times.append(time_limit)
            real_times.append(time_limit)
            per_instance.append({"instance": inst, "all_failed": True})
            continue

        # 1. Configuration Oracle
        best_c, best_r = min(valid, key=lambda pair: _config_rank_key(pair[0], pair[1]))
        cfg_winner_counts[best_c] += 1
        c_solved = e2e_diff.is_verified_solved(best_r)
        if c_solved:
            cfg_solved += 1
            cfg_times.append(min(best_r.wall_time_s, time_limit))
        else:
            cfg_times.append(time_limit)
            if best_r.gap_pct is not None and math.isfinite(best_r.gap_pct):
                cfg_unsolved_gaps.append(best_r.gap_pct)
        if e2e_diff.has_feasible_or_proven(best_r):
            cfg_feas += 1

        # 2. Primal Oracle
        primals = [r.primal for _, r in valid if e2e_diff.has_checked_incumbent(r) and r.primal is not None]
        proof_no_primal = any(e2e_diff.is_proof_without_primal(r) for _, r in valid)
        p_oracle = min(primals) if primals else None
        if p_oracle is not None:
            primal_oracle_feas += 1
            primal_oracle_checked += 1
        elif proof_no_primal:
            primal_oracle_feas += 1
            primal_oracle_proof_no_primal += 1

        ref_r = configs[best_single_name][inst]
        if (
            p_oracle is not None
            and not e2e_diff.is_failed(ref_r)
            and (
                ref_r.primal is None
                or not math.isfinite(ref_r.primal)
                or p_oracle < ref_r.primal - bench.obj_tol(ref_r.primal)
            )
        ):
            primal_improved_vs_best_cfg += 1

        # 3. Dual Oracle
        duals = [r.dual for _, r in valid if r.dual is not None and math.isfinite(r.dual)]
        d_oracle = max(duals) if duals else None
        if d_oracle is not None:
            dual_oracle_finite += 1
        if (
            d_oracle is not None
            and not e2e_diff.is_failed(ref_r)
            and (
                ref_r.dual is None
                or not math.isfinite(ref_r.dual)
                or d_oracle > ref_r.dual + bench.obj_tol(ref_r.dual)
            )
        ):
            dual_improved_vs_best_cfg += 1

        # Virtual-best primal+dual closure/gap
        vb_is_closed = c_solved
        vb_gap: float | None = 0.0 if vb_is_closed else None
        if not vb_is_closed and p_oracle is not None and d_oracle is not None:
            if d_oracle >= p_oracle - bench.obj_tol(p_oracle, d_oracle):
                vb_is_closed = True
                vb_gap = 0.0
            else:
                vb_gap = e2e_diff.compute_gap_pct(p_oracle, d_oracle)
        if vb_is_closed:
            vb_closed += 1
        elif vb_gap is not None and math.isfinite(vb_gap):
            vb_unsolved_gaps.append(vb_gap)

        # 4. Budget-Matched Realizable (T / K) Portfolio
        r_solved = False
        r_wall = time_limit
        r_feas = False
        r_gap: float | None = None

        if budget_configs is not None:
            b_valid = [
                (cname, budget_configs[cname][inst])
                for cname in names
                if inst in budget_configs.get(cname, {})
                and not e2e_diff.is_failed(budget_configs[cname][inst])
            ]
            b_solved_times = [
                r.wall_time_s for _, r in b_valid if e2e_diff.is_verified_solved(r)
            ]
            if b_solved_times:
                r_solved = True
                r_wall = min(time_limit, k * min(b_solved_times))
                r_feas = True
                r_gap = 0.0
            else:
                b_primals = [
                    r.primal
                    for _, r in b_valid
                    if e2e_diff.has_checked_incumbent(r) and r.primal is not None
                ]
                b_duals = [
                    r.dual for _, r in b_valid if r.dual is not None and math.isfinite(r.dual)
                ]
                b_proof = any(e2e_diff.is_proof_without_primal(r) for _, r in b_valid)
                if b_primals or b_proof:
                    r_feas = True
                if b_primals and b_duals:
                    bp = min(b_primals)
                    bd = max(b_duals)
                    if bd >= bp - bench.obj_tol(bp, bd):
                        r_solved = True
                        r_gap = 0.0
                    else:
                        r_gap = e2e_diff.compute_gap_pct(bp, bd)
        else:
            slice_solved_times = [
                r.wall_time_s
                for _, r in valid
                if e2e_diff.is_verified_solved(r) and r.wall_time_s <= slice_budget + 1e-9
            ]
            if slice_solved_times:
                r_solved = True
                r_wall = min(time_limit, k * min(slice_solved_times))
                r_feas = True
                r_gap = 0.0
            else:
                # Check incumbent histories or time_to_first_feasible_s within slice_budget
                hist_primals: list[float] = []
                if incumbent_histories:
                    for cname, _ in valid:
                        pts = incumbent_histories.get(cname, {}).get(inst, [])
                        vals_in_slice = [v for t, v in pts if t <= slice_budget + 1e-9]
                        if vals_in_slice:
                            hist_primals.append(min(vals_in_slice))
                ttf_feas = any(
                    e2e_diff.has_checked_incumbent(r)
                    and r.time_to_first_feasible_s is not None
                    and r.time_to_first_feasible_s <= slice_budget + 1e-9
                    for _, r in valid
                )
                if hist_primals or ttf_feas:
                    r_feas = True
                # If incumbent histories are supplied and valid root/dual bounds are known, compute conservative slice gap
                if hist_primals:
                    slice_duals = [
                        rb
                        for _, r in valid
                        if (rb := e2e_diff._root_bound(r)) is not None
                        and ((r.presolve_s or 0.0) + (r.root_lp_s or 0.0) <= slice_budget + 1e-9)
                    ]
                    if slice_duals:
                        r_gap = e2e_diff.compute_gap_pct(min(hist_primals), max(slice_duals))

        if r_solved:
            real_solved += 1
        if r_feas:
            real_feas += 1
        real_times.append(r_wall)
        if not r_solved and r_gap is not None and math.isfinite(r_gap):
            real_unsolved_gaps.append(r_gap)

        per_instance.append(
            {
                "instance": inst,
                "config_oracle_winner": best_c,
                "config_oracle_solved": c_solved,
                "primal_oracle": p_oracle,
                "dual_oracle": d_oracle,
                "virtual_best_closed": vb_is_closed,
                "virtual_best_gap_pct": round(vb_gap, 3) if vb_gap is not None else None,
                "realizable_solved": r_solved,
                "realizable_wall_time_s": round(r_wall, 4),
                "realizable_feasible": r_feas,
            }
        )

    n = len(common_insts)
    return {
        "configs": names,
        "k": k,
        "time_limit_s": time_limit,
        "slice_budget_s": round(slice_budget, 4),
        "common_instances": n,
        "union_instances": union_count,
        "best_single_config": best_single_name,
        "per_config": per_config,
        "config_oracle": {
            "solved": cfg_solved,
            "feasible_or_proven": cfg_feas,
            "sgm_time_s": round(bench.shifted_geom_mean(cfg_times, shift=10.0), 4),
            "mean_unsolved_gap_pct": (
                round(statistics.mean(cfg_unsolved_gaps), 3) if cfg_unsolved_gaps else None
            ),
            "unsolved_gap_n": len(cfg_unsolved_gaps),
            "winner_counts": cfg_winner_counts,
        },
        "primal_oracle": {
            "feasible_or_proven": primal_oracle_feas,
            "checked_incumbents": primal_oracle_checked,
            "proofs_without_primal": primal_oracle_proof_no_primal,
            "improved_vs_best_single": primal_improved_vs_best_cfg,
        },
        "dual_oracle": {
            "finite_dual_count": dual_oracle_finite,
            "improved_vs_best_single": dual_improved_vs_best_cfg,
            "virtual_best_closed": vb_closed,
            "virtual_best_mean_unsolved_gap_pct": (
                round(statistics.mean(vb_unsolved_gaps), 3) if vb_unsolved_gaps else None
            ),
            "virtual_best_unsolved_gap_n": len(vb_unsolved_gaps),
        },
        "realizable_portfolio": {
            "mode": real_mode,
            "slice_budget_s": round(slice_budget, 4),
            "solved": real_solved,
            "feasible_or_proven": real_feas,
            "sgm_time_s": round(bench.shifted_geom_mean(real_times, shift=10.0), 4),
            "mean_unsolved_gap_pct": (
                round(statistics.mean(real_unsolved_gaps), 3) if real_unsolved_gaps else None
            ),
            "unsolved_gap_n": len(real_unsolved_gaps),
            "delta_solved_vs_best_single": real_solved - best_single["solved"],
            "oracle_headroom_solved": cfg_solved - real_solved,
        },
        "per_instance": per_instance,
    }


def format_portfolio_markdown(report: dict) -> str:
    n = report["common_instances"]
    lines: list[str] = []
    lines.append(
        f"## Portfolio Oracle & Realizable Equal-Budget Analysis "
        f"(K={report['k']}, T={report['time_limit_s']:.1f}s, slice={report['slice_budget_s']:.2f}s, n={n})"
    )
    lines.append("")
    lines.append("| Strategy | Solved | Feasible / Proven | SGM Time (10s) | Mean Unsolved Gap (n) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for cfg in report["per_config"]:
        mg = (
            f"{cfg['mean_unsolved_gap_pct']:.2f}% (n={cfg['unsolved_gap_n']})"
            if cfg["mean_unsolved_gap_pct"] is not None
            else "—"
        )
        lines.append(
            f"| config `{cfg['name']}` | {cfg['solved']}/{n} | {cfg['feasible_or_proven']}/{n} | "
            f"{cfg['sgm_time_s']:.3f}s | {mg} |"
        )

    co = report["config_oracle"]
    co_mg = (
        f"{co['mean_unsolved_gap_pct']:.2f}% (n={co['unsolved_gap_n']})"
        if co["mean_unsolved_gap_pct"] is not None
        else "—"
    )
    lines.append(
        f"| **Configuration Oracle** | **{co['solved']}/{n}** | **{co['feasible_or_proven']}/{n}** | "
        f"**{co['sgm_time_s']:.3f}s** | {co_mg} |"
    )

    po = report["primal_oracle"]
    do = report["dual_oracle"]
    vb_mg = (
        f"{do['virtual_best_mean_unsolved_gap_pct']:.2f}% (n={do['virtual_best_unsolved_gap_n']})"
        if do["virtual_best_mean_unsolved_gap_pct"] is not None
        else "—"
    )
    lines.append(
        f"| **Primal + Dual Oracle (Virtual Best)** | **{do['virtual_best_closed']}/{n}** | "
        f"**{po['feasible_or_proven']}/{n}** | — | {vb_mg} |"
    )

    rp = report["realizable_portfolio"]
    rp_mg = (
        f"{rp['mean_unsolved_gap_pct']:.2f}% (n={rp['unsolved_gap_n']})"
        if rp["mean_unsolved_gap_pct"] is not None
        else "—"
    )
    lines.append(
        f"| **Realizable T/K Portfolio** (`{rp['mode']}`) | **{rp['solved']}/{n}** | "
        f"**{rp['feasible_or_proven']}/{n}** | **{rp['sgm_time_s']:.3f}s** | {rp_mg} |"
    )
    lines.append("")
    lines.append(
        f"- Best single config: `{report['best_single_config']}` | "
        f"Realizable delta vs best single: **{rp['delta_solved_vs_best_single']:+d}** solved | "
        f"Unrealized oracle headroom: **{rp['oracle_headroom_solved']}** solved"
    )
    lines.append(
        f"- Primal oracle improved incumbent on **{po['improved_vs_best_single']}** instances vs best single; "
        f"Dual oracle tightened bound on **{do['improved_vs_best_single']}** instances vs best single."
    )
    winners = ", ".join(f"`{k}`={v}" for k, v in co["winner_counts"].items())
    lines.append(f"- Config oracle winners: {winners}")
    return "\n".join(lines) + "\n"


def _effective_root_bound(r: bench.RunResult) -> float | None:
    if r.root_bound_after_cuts is not None and math.isfinite(r.root_bound_after_cuts):
        return r.root_bound_after_cuts
    if (r.nodes is None or r.nodes <= 1) and r.dual is not None and math.isfinite(r.dual):
        return r.dual
    if r.root_lp_bound is not None and math.isfinite(r.root_lp_bound):
        return r.root_lp_bound
    return None


def compute_cut_ablation(
    baseline: dict[str, bench.RunResult],
    ablations: dict[str, dict[str, bench.RunResult]],
    solu_map: dict[str, bench.SoluEntry] | None = None,
) -> dict:
    """Computes exact leave-one-out marginal root-bound gain and wall-time cost per cut family."""
    solu_map = solu_map or {}
    families_summary: list[dict] = []

    for fam, amap in ablations.items():
        common = sorted(set(baseline.keys()) & set(amap.keys()))
        paired_rows: list[dict] = []
        bound_gains: list[float] = []
        rel_gains: list[float] = []
        gap_closed_pps: list[float] = []
        wall_deltas: list[float] = []
        cuts_time_deltas: list[float] = []
        lp_iter_deltas: list[int] = []
        improved = 0
        hurt = 0
        neutral = 0

        for inst in common:
            b = baseline[inst]
            a = amap[inst]
            if e2e_diff.is_failed(b) or e2e_diff.is_failed(a):
                continue
            b_rb = _effective_root_bound(b)
            a_rb = _effective_root_bound(a)
            if b_rb is None or a_rb is None:
                continue

            delta_bound = b_rb - a_rb
            scale = max(1.0, abs(b_rb), abs(a_rb))
            rel_gain_pct = 100.0 * delta_bound / scale
            if delta_bound > 1e-6 * scale:
                improved += 1
            elif delta_bound < -1e-6 * scale:
                hurt += 1
            else:
                neutral += 1

            # Marginal % of LP-to-IP gap closed when an upper bound & pre-cut LP bound exist
            ub: float | None = None
            se = solu_map.get(inst)
            if se is not None and se.kind in ("opt", "best") and se.value is not None:
                ub = se.value
            elif b.primal is not None and math.isfinite(b.primal):
                ub = b.primal
            elif a.primal is not None and math.isfinite(a.primal):
                ub = a.primal

            lp0 = (
                b.root_lp_bound
                if (b.root_lp_bound is not None and math.isfinite(b.root_lp_bound))
                else (
                    a.root_lp_bound
                    if (a.root_lp_bound is not None and math.isfinite(a.root_lp_bound))
                    else None
                )
            )
            gap_closed_pp: float | None = None
            if ub is not None and lp0 is not None and ub > lp0 + 1e-6:
                gap_closed_pp = 100.0 * delta_bound / (ub - lp0)
                gap_closed_pps.append(gap_closed_pp)

            delta_wall = b.wall_time_s - a.wall_time_s
            wall_deltas.append(delta_wall)
            delta_cuts_s = (
                b.cuts_s - a.cuts_s
                if (
                    b.cuts_s is not None
                    and a.cuts_s is not None
                    and math.isfinite(b.cuts_s)
                    and math.isfinite(a.cuts_s)
                )
                else None
            )
            if delta_cuts_s is not None:
                cuts_time_deltas.append(delta_cuts_s)

            delta_iters = (
                b.lp_iters - a.lp_iters
                if (b.lp_iters is not None and a.lp_iters is not None)
                else None
            )
            if delta_iters is not None:
                lp_iter_deltas.append(delta_iters)

            bound_gains.append(delta_bound)
            rel_gains.append(rel_gain_pct)
            paired_rows.append(
                {
                    "instance": inst,
                    "base_root_bound": b_rb,
                    "without_family_root_bound": a_rb,
                    "marginal_bound_gain": round(delta_bound, 6),
                    "marginal_rel_gain_pct": round(rel_gain_pct, 4),
                    "marginal_gap_closed_pp": (
                        round(gap_closed_pp, 4) if gap_closed_pp is not None else None
                    ),
                    "marginal_wall_time_s": round(delta_wall, 6),
                    "marginal_cuts_time_s": (
                        round(delta_cuts_s, 6) if delta_cuts_s is not None else None
                    ),
                    "marginal_lp_iters": delta_iters,
                }
            )

        total_wall_cost = sum(wall_deltas)
        total_cuts_cost = sum(cuts_time_deltas) if cuts_time_deltas else None
        mean_rel = statistics.mean(rel_gains) if rel_gains else 0.0
        mean_gap_pp = statistics.mean(gap_closed_pps) if gap_closed_pps else None
        cost_denom = max(total_wall_cost, 1e-6)
        gain_per_sec = (sum(rel_gains) / cost_denom) if total_wall_cost > 0 else None

        families_summary.append(
            {
                "family": fam,
                "paired_instances": len(paired_rows),
                "improved_count": improved,
                "hurt_count": hurt,
                "neutral_count": neutral,
                "sum_marginal_bound_gain": round(sum(bound_gains), 6),
                "mean_marginal_bound_gain": round(statistics.mean(bound_gains), 6) if bound_gains else 0.0,
                "mean_marginal_rel_gain_pct": round(mean_rel, 4),
                "mean_marginal_gap_closed_pp": round(mean_gap_pp, 4) if mean_gap_pp is not None else None,
                "gap_closed_n": len(gap_closed_pps),
                "total_marginal_wall_time_s": round(total_wall_cost, 4),
                "mean_marginal_wall_time_s": round(statistics.mean(wall_deltas), 4) if wall_deltas else 0.0,
                "total_marginal_cuts_time_s": (
                    round(total_cuts_cost, 4) if total_cuts_cost is not None else None
                ),
                "mean_marginal_lp_iters": (
                    round(statistics.mean(lp_iter_deltas), 1) if lp_iter_deltas else None
                ),
                "rel_gain_pct_per_wall_s": round(gain_per_sec, 3) if gain_per_sec is not None else None,
                "per_instance": paired_rows,
            }
        )

    families_summary.sort(key=lambda d: (-d["mean_marginal_rel_gain_pct"], d["family"]))
    return {"families": families_summary}


def format_cut_ablation_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append("## Leave-One-Out Cut-Family Marginal Attribution")
    lines.append("")
    lines.append(
        "| Cut Family | Paired | Improved / Hurt / Neutral | Mean Marginal Bound Gain | "
        "Mean Rel Gain (%) | Mean Gap Closed (pp, n) | Total Wall Cost (s) | Mean LP Iters Delta |"
    )
    lines.append("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for f in report["families"]:
        gc = (
            f"{f['mean_marginal_gap_closed_pp']:+.2f}pp (n={f['gap_closed_n']})"
            if f["mean_marginal_gap_closed_pp"] is not None
            else "—"
        )
        lpi = f"{f['mean_marginal_lp_iters']:+.1f}" if f["mean_marginal_lp_iters"] is not None else "—"
        lines.append(
            f"| `{f['family']}` | {f['paired_instances']} | "
            f"{f['improved_count']} / {f['hurt_count']} / {f['neutral_count']} | "
            f"{f['mean_marginal_bound_gain']:+.4g} | {f['mean_marginal_rel_gain_pct']:+.3f}% | "
            f"{gc} | {f['total_marginal_wall_time_s']:+.3f}s | {lpi} |"
        )
    return "\n".join(lines) + "\n"


def run_root_cut_ablation(
    mps_paths: list[Path],
    families: list[str],
    solver_bin: Path,
    time_limit: float,
    seed: int,
    out_dir: Path,
    node_limit: int = 1,
) -> tuple[dict[str, bench.RunResult], dict[str, dict[str, bench.RunResult]]]:
    """Runs root-node (`--node-limit 1`) baseline + leave-one-out `--disable <family>` trials."""
    if not solver_bin.exists():
        raise RuntimeError(f"Solver binary missing: {solver_bin}")
    out_dir.mkdir(parents=True, exist_ok=True)
    solu_map = bench.parse_solu(bench.SOLU_FILE)

    def _run_arm(label: str, disable: str | None) -> dict[str, bench.RunResult]:
        results: list[bench.RunResult] = []
        for mps in mps_paths:
            inst = bench.instance_name(mps)
            with tempfile.TemporaryDirectory(prefix=f"cut_abl_{label}_") as td:
                wd = Path(td)
                sol_path = wd / "solver.sol"
                json_path = wd / "solver.json"
                cmd = [
                    str(solver_bin),
                    "solve",
                    str(mps),
                    "--time-limit",
                    str(time_limit),
                    "--threads",
                    "1",
                    "--seed",
                    str(seed),
                    "--node-limit",
                    str(node_limit),
                    "--sol-out",
                    str(sol_path),
                    "--json-out",
                    str(json_path),
                    "--quiet",
                ]
                if disable:
                    cmd.extend(["--disable", disable])
                t0 = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=wd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=max(time_limit + 30.0, 35.0),
                )
                elapsed = time.perf_counter() - t0
                errors: list[str] = []
                if not json_path.exists():
                    results.append(
                        bench.RunResult(
                            instance=inst,
                            solver=label,
                            status="ERROR",
                            primal=None,
                            dual=None,
                            gap_pct=None,
                            nodes=None,
                            wall_time_s=elapsed,
                            check_ok=False,
                            solchecker_ok=None,
                            solu_ok=False,
                            errors=[f"exit={proc.returncode}: {proc.stderr.strip()}"],
                        )
                    )
                    continue
                data = json.loads(json_path.read_text(encoding="utf-8"))
                phases = data.get("phases") or {}
                tel = data.get("telemetry") or {}
                search_tel = tel.get("search") or {}
                check_ok = True
                solchecker_ok: bool | None = None
                has_sol = sol_path.exists() and sol_path.stat().st_size > 0
                if has_sol:
                    check_ok, solchecker_ok, v_errs = bench.verify_solution_files(mps, sol_path)
                    errors.extend(v_errs)
                solu_ok, s_errs = bench.check_solu_consistency(
                    data.get("status", "UNKNOWN"),
                    data.get("primal_bound"),
                    data.get("dual_bound"),
                    solu_map.get(inst),
                    has_sol=has_sol,
                )
                errors.extend(s_errs)
                results.append(
                    bench.RunResult(
                        instance=inst,
                        solver=label,
                        status=data.get("status", "UNKNOWN"),
                        primal=data.get("primal_bound"),
                        dual=data.get("dual_bound"),
                        gap_pct=data.get("gap_pct"),
                        nodes=data.get("nodes"),
                        wall_time_s=elapsed,
                        internal_time_s=data.get("wall_time_s"),
                        lp_iters=data.get("lp_iters"),
                        cuts_applied=data.get("cuts_applied"),
                        presolve_s=phases.get("presolve_s"),
                        root_lp_s=phases.get("root_lp_s"),
                        cuts_s=phases.get("cuts_s"),
                        root_lp_bound=search_tel.get("root_bound_before_cuts") or tel.get("root_lp_bound"),
                        root_bound_after_cuts=search_tel.get("root_bound_after_cuts"),
                        check_ok=check_ok,
                        solchecker_ok=solchecker_ok,
                        solu_ok=solu_ok,
                        errors=errors,
                    )
                )
        bench.write_results_csv_atomic(out_dir / f"{label}.csv", results)
        return {r.instance: r for r in results}

    base_map = _run_arm("baseline", None)
    abl_maps = {fam: _run_arm(fam, fam) for fam in families}
    return base_map, abl_maps


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Portfolio oracles (Config/Primal/Dual/Realizable T/K) and leave-one-out cut attribution."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_port = sub.add_parser("portfolio", help="Compute portfolio oracles and realizable T/K portfolio.")
    p_port.add_argument("csvs", nargs="+", type=Path, help="Two or more benchmark CSV files (one per config).")
    p_port.add_argument(
        "--names",
        type=str,
        default=None,
        help="Comma-separated config names matching CSVs (default: file stems).",
    )
    p_port.add_argument(
        "--solver",
        type=str,
        default=bench.RUST_SOLVER_NAME,
        help="Solver column value to extract from multi-solver CSVs (default: edt-solver; pass '' for all).",
    )
    p_port.add_argument("--time-limit", type=float, default=None)
    p_port.add_argument(
        "--budget-csvs",
        nargs="+",
        type=Path,
        default=None,
        help="Optional split-budget (T/K) CSVs in same order as `csvs` for exact realizable portfolio scoring.",
    )
    p_port.add_argument(
        "--histories",
        nargs="+",
        type=Path,
        default=None,
        help="Optional incumbent-history JSON files in same order as `csvs`.",
    )
    p_port.add_argument("--json-out", type=Path, default=None)
    p_port.add_argument("--md-out", type=Path, default=None)

    p_cut = sub.add_parser("cut-ablation", help="Exact leave-one-out marginal root-bound gain per cut family.")
    p_cut.add_argument("--baseline", type=Path, default=None, help="Baseline benchmark CSV.")
    p_cut.add_argument(
        "--ablation",
        action="append",
        default=[],
        metavar="FAMILY=CSV",
        help="Leave-one-out CSV for a cut family (repeatable, e.g. --ablation cmir=no_cmir.csv).",
    )
    p_cut.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Directory containing `<family>.csv` files (and optional `baseline.csv`).",
    )
    p_cut.add_argument("--solver", type=str, default=bench.RUST_SOLVER_NAME)
    p_cut.add_argument("--solu", type=Path, default=bench.SOLU_FILE)
    p_cut.add_argument("--run", action="store_true", help="Execute leave-one-out root runs directly.")
    p_cut.add_argument("--mps", nargs="*", type=Path, default=[], help="Instance paths for `--run`.")
    p_cut.add_argument("--families", type=str, default=",".join(DEFAULT_CUT_FAMILIES))
    p_cut.add_argument("--solver-bin", type=Path, default=bench.RUST_SOLVER_BIN)
    p_cut.add_argument("--time-limit", type=float, default=5.0)
    p_cut.add_argument("--seed", type=int, default=42)
    p_cut.add_argument("--out-dir", type=Path, default=Path("/tmp/cut_ablation_run"))
    p_cut.add_argument("--json-out", type=Path, default=None)
    p_cut.add_argument("--md-out", type=Path, default=None)

    args = parser.parse_args()

    if args.cmd == "portfolio":
        if len(args.csvs) < 2:
            print("error: portfolio requires at least 2 CSV files", file=sys.stderr)
            return 2
        names = (
            [n.strip() for n in args.names.split(",") if n.strip()]
            if args.names
            else [p.stem for p in args.csvs]
        )
        if len(names) != len(args.csvs):
            print("error: --names count must match number of CSVs", file=sys.stderr)
            return 2
        sfilter = args.solver if args.solver else None
        configs = {name: load_config_map(p, solver_filter=sfilter) for name, p in zip(names, args.csvs)}
        all_rows = [r for m in configs.values() for r in m.values()]
        tl = args.time_limit if args.time_limit is not None else e2e_diff.infer_time_limit(all_rows)

        budget_configs = None
        if args.budget_csvs:
            if len(args.budget_csvs) != len(names):
                print("error: --budget-csvs count must match number of CSVs", file=sys.stderr)
                return 2
            budget_configs = {
                name: load_config_map(p, solver_filter=sfilter)
                for name, p in zip(names, args.budget_csvs)
            }

        histories = None
        if args.histories:
            if len(args.histories) != len(names):
                print("error: --histories count must match number of CSVs", file=sys.stderr)
                return 2
            histories = {name: _load_incumbent_history(p) for name, p in zip(names, args.histories)}

        report = compute_portfolio_analysis(
            configs=configs,
            time_limit=tl,
            budget_configs=budget_configs,
            incumbent_histories=histories,
        )
        md = format_portfolio_markdown(report)
        print(md, end="")
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
        return 0

    if args.cmd == "cut-ablation":
        sfilter = args.solver if args.solver else None
        solu_map = bench.parse_solu(args.solu) if args.solu and args.solu.exists() else {}
        if args.run:
            if not args.mps:
                print("error: --run requires one or more `--mps` paths", file=sys.stderr)
                return 2
            fams = [f.strip() for f in args.families.split(",") if f.strip()]
            base_map, abl_maps = run_root_cut_ablation(
                mps_paths=args.mps,
                families=fams,
                solver_bin=args.solver_bin,
                time_limit=args.time_limit,
                seed=args.seed,
                out_dir=args.out_dir,
            )
        else:
            base_path = args.baseline
            abl_paths: dict[str, Path] = {}
            if args.ablation_dir is not None:
                if base_path is None and (args.ablation_dir / "baseline.csv").exists():
                    base_path = args.ablation_dir / "baseline.csv"
                for p in sorted(args.ablation_dir.glob("*.csv")):
                    if p.stem != "baseline":
                        abl_paths[p.stem] = p
            for item in args.ablation:
                if "=" not in item:
                    print(f"error: --ablation expects FAMILY=PATH, got '{item}'", file=sys.stderr)
                    return 2
                fam, path_s = item.split("=", 1)
                abl_paths[fam.strip()] = Path(path_s.strip())
            if base_path is None or not base_path.exists():
                print("error: --baseline CSV is required (or place baseline.csv in --ablation-dir)", file=sys.stderr)
                return 2
            if not abl_paths:
                print("error: provide at least one --ablation FAMILY=CSV or --ablation-dir", file=sys.stderr)
                return 2
            base_map = load_config_map(base_path, solver_filter=sfilter)
            abl_maps = {fam: load_config_map(p, solver_filter=sfilter) for fam, p in abl_paths.items()}

        report = compute_cut_ablation(base_map, abl_maps, solu_map=solu_map)
        md = format_cut_ablation_markdown(report)
        print(md, end="")
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
