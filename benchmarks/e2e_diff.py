#!/usr/bin/env python3
"""3-way end-to-end benchmark comparison and automated bottleneck attribution (`solver` vs `HiGHS` vs `SCIP`).

Usage:
    python3 benchmarks/e2e_diff.py benchmarks/results/latest/tier2_10s.csv
    python3 benchmarks/e2e_diff.py run10s.csv run30s.csv --record-experiment exp01 --commit abc123 --note "baseline"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

BOTTLENECK_BUCKETS = (
    "presolve_slow",
    "weak_root_bound",
    "slow_lp_throughput",
    "excess_nodes",
    "weak_primal",
)

WEAK_ROOT_SUBBUCKETS = (
    "pre_cut_lag",
    "separation_lag",
    "missing_root_snapshot",
)

FAILURE_TAGS = (
    "missing_feasible",
    "weak_primal",
    "weak_root_pre_cut",
    "weak_root_separation",
    "excess_nodes",
    "slow_lp",
    "presolve_slow",
    "numerical_unknown",
)

SOLVER_ORDER = ("edt-solver", "solver", "highs", "scip", "cbc")


def load_csv_results(path: Path) -> list[bench.RunResult]:
    results, _ = bench.load_resume_csv(path)
    return results


def is_failed(r: bench.RunResult) -> bool:
    return (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or bool(r.errors)


def is_verified_solved(r: bench.RunResult) -> bool:
    return (not is_failed(r)) and r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")


def has_checked_incumbent(r: bench.RunResult) -> bool:
    if is_failed(r):
        return False
    return r.primal is not None and math.isfinite(r.primal)


def is_proof_without_primal(r: bench.RunResult) -> bool:
    if is_failed(r):
        return False
    return (r.primal is None or not math.isfinite(r.primal)) and r.status in ("INFEASIBLE", "UNBOUNDED")


def has_feasible_or_proven(r: bench.RunResult) -> bool:
    return has_checked_incumbent(r) or is_proof_without_primal(r)


def validate_unique_balanced_pairs(results: list[bench.RunResult]) -> list[str]:
    """Validates unique `(instance, solver)` keys and equal instance sets across solvers."""
    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    dups: list[tuple[str, str]] = []
    by_solver: dict[str, set[str]] = defaultdict(set)
    for r in results:
        key = (r.instance, r.solver)
        if key in seen:
            dups.append(key)
        seen.add(key)
        by_solver[r.solver].add(r.instance)
    if dups:
        warnings.append(f"duplicate (instance, solver) rows: {len(dups)} (first: {dups[0]})")
    solvers = ordered_solvers(results)
    if len(solvers) >= 2:
        ref = by_solver[solvers[0]]
        for s in solvers[1:]:
            if by_solver[s] != ref:
                missing = len(ref - by_solver[s])
                extra = len(by_solver[s] - ref)
                warnings.append(
                    f"unbalanced instance sets: {solvers[0]}({len(ref)}) vs {s}({len(by_solver[s])}) "
                    f"[missing={missing}, extra={extra}]"
                )
    return warnings


def compute_gap_pct(primal: float, dual: float) -> float:
    denom = max(abs(primal), abs(dual), 1e-10)
    return abs(primal - dual) / denom * 100.0


def decompose_gap_difference(
    s: bench.RunResult,
    r: bench.RunResult,
) -> tuple[float, float] | None:
    """Shapley decomposition of `gap(s) - gap(r)` into `(primal_contribution, dual_contribution)` in pp.

    Positive values mean `solver` is worse than `rival` along that component; negative means better.
    Exact additivity holds: `primal_contribution + dual_contribution == gap(P_s, D_s) - gap(P_r, D_r)`.
    """
    if (
        s.primal is None
        or s.dual is None
        or r.primal is None
        or r.dual is None
        or not (
            math.isfinite(s.primal)
            and math.isfinite(s.dual)
            and math.isfinite(r.primal)
            and math.isfinite(r.dual)
        )
    ):
        return None
    g_ss = compute_gap_pct(s.primal, s.dual)
    g_rr = compute_gap_pct(r.primal, r.dual)
    g_sr = compute_gap_pct(s.primal, r.dual)
    g_rs = compute_gap_pct(r.primal, s.dual)
    primal_contrib = 0.5 * ((g_sr - g_rr) + (g_ss - g_rs))
    dual_contrib = 0.5 * ((g_rs - g_rr) + (g_ss - g_sr))
    return primal_contrib, dual_contrib


def compute_paired_coverage(
    by_inst: dict[str, dict[str, bench.RunResult]],
    base_solver: str,
    rival: str,
) -> dict:
    """Computes matched-pair coverage and common-subset unsolved gap vs one rival.

    Excludes any pair where either side failed verification and reports excluded instances by name.
    Splits checked incumbents from proofs without a primal (`INFEASIBLE`/`UNBOUNDED`) and counts
    missing gaps so unmatched denominators cannot disguise coverage losses.
    """
    excluded: list[dict] = []
    valid_pairs = 0
    both_cov = 0
    only_ours = 0
    only_ours_primal = 0
    only_ours_proof_no_primal = 0
    only_rival = 0
    only_rival_primal = 0
    only_rival_proof_no_primal = 0
    neither = 0
    proofs_only_ours = 0
    proofs_only_rival = 0
    common_gaps_ours: list[float] = []
    common_gaps_rival: list[float] = []
    primal_contribs: list[float] = []
    dual_contribs: list[float] = []
    missing_gap_ours = 0
    missing_gap_rival = 0

    for inst, smap in sorted(by_inst.items()):
        if base_solver not in smap or rival not in smap:
            continue
        s = smap[base_solver]
        r = smap[rival]
        s_fail = is_failed(s)
        r_fail = is_failed(r)
        if s_fail or r_fail:
            excluded.append(
                {
                    "instance": inst,
                    "ours_failed": s_fail,
                    "rival_failed": r_fail,
                    "ours_errors": list(s.errors),
                    "rival_errors": list(r.errors),
                }
            )
            continue

        valid_pairs += 1
        s_cov = has_feasible_or_proven(s)
        r_cov = has_feasible_or_proven(r)
        if s_cov and r_cov:
            both_cov += 1
        elif s_cov and not r_cov:
            only_ours += 1
            if has_checked_incumbent(s):
                only_ours_primal += 1
            else:
                only_ours_proof_no_primal += 1
        elif r_cov and not s_cov:
            only_rival += 1
            if has_checked_incumbent(r):
                only_rival_primal += 1
            else:
                only_rival_proof_no_primal += 1
        else:
            neither += 1

        s_sol = is_verified_solved(s)
        r_sol = is_verified_solved(r)
        if s_sol and not r_sol:
            proofs_only_ours += 1
        elif r_sol and not s_sol:
            proofs_only_rival += 1

        s_has_gap = (not s_sol) and s.gap_pct is not None and math.isfinite(s.gap_pct)
        r_has_gap = (not r_sol) and r.gap_pct is not None and math.isfinite(r.gap_pct)
        if not s_sol and not s_has_gap:
            missing_gap_ours += 1
        if not r_sol and not r_has_gap:
            missing_gap_rival += 1
        if s_has_gap and r_has_gap:
            assert s.gap_pct is not None and r.gap_pct is not None
            common_gaps_ours.append(s.gap_pct)
            common_gaps_rival.append(r.gap_pct)
            decomp = decompose_gap_difference(s, r)
            if decomp is not None:
                primal_contribs.append(decomp[0])
                dual_contribs.append(decomp[1])

    mean_primal_c = round(statistics.mean(primal_contribs), 2) if primal_contribs else None
    mean_dual_c = round(statistics.mean(dual_contribs), 2) if dual_contribs else None

    return {
        "rival": rival,
        "valid_pairs": valid_pairs,
        "excluded_failures": excluded,
        "both_covered": both_cov,
        "only_ours": only_ours,
        "only_ours_primal": only_ours_primal,
        "only_ours_proof_no_primal": only_ours_proof_no_primal,
        "only_rival": only_rival,
        "only_rival_primal": only_rival_primal,
        "only_rival_proof_no_primal": only_rival_proof_no_primal,
        "neither": neither,
        "proofs_only_ours": proofs_only_ours,
        "proofs_only_rival": proofs_only_rival,
        "common_unsolved_finite_gaps": len(common_gaps_ours),
        "common_mean_gap_ours_pct": (
            round(statistics.mean(common_gaps_ours), 2) if common_gaps_ours else None
        ),
        "common_mean_gap_rival_pct": (
            round(statistics.mean(common_gaps_rival), 2) if common_gaps_rival else None
        ),
        "primal_contribution": mean_primal_c,
        "dual_contribution": mean_dual_c,
        "gap_decomp_n": len(primal_contribs),
        "missing_gap_ours": missing_gap_ours,
        "missing_gap_rival": missing_gap_rival,
    }


def effective_gap_pct(r: bench.RunResult) -> float:
    if is_verified_solved(r):
        return 0.0
    if r.gap_pct is not None and math.isfinite(r.gap_pct):
        return max(0.0, r.gap_pct)
    return math.inf


def lp_iters_per_sec(r: bench.RunResult) -> float | None:
    if r.lp_iters is None or r.lp_iters <= 0:
        return None
    overhead = (r.presolve_s or 0.0) + (r.parse_s or 0.0)
    base_time = r.internal_time_s if r.internal_time_s is not None else r.wall_time_s
    active = max(base_time - overhead, 1e-3)
    return r.lp_iters / active


def infer_time_limit(results: list[bench.RunResult]) -> float:
    tl_times = [r.wall_time_s for r in results if r.status == "TIME_LIMIT" and r.wall_time_s > 0]
    if tl_times:
        med = statistics.median(tl_times)
        for cand in (1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0):
            if abs(med - cand) / cand <= 0.15:
                return cand
        return round(med, 2)
    max_t = max((r.wall_time_s for r in results), default=10.0)
    return max(1.0, round(max_t, 2))


def ordered_solvers(results: list[bench.RunResult]) -> list[str]:
    present = {r.solver for r in results}
    ordered = [s for s in SOLVER_ORDER if s in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def compute_scorecard(results: list[bench.RunResult], time_limit: float) -> dict[str, dict]:
    scorecard: dict[str, dict] = {}
    for sname in ordered_solvers(results):
        rows = [r for r in results if r.solver == sname]
        if not rows:
            continue
        n = len(rows)
        solved = sum(1 for r in rows if is_verified_solved(r))
        failures = sum(1 for r in rows if is_failed(r))
        times = [
            min(r.wall_time_s, time_limit) if is_verified_solved(r) else time_limit
            for r in rows
        ]
        sgm = bench.shifted_geom_mean(times, shift=10.0)
        unsolved_gaps = [
            r.gap_pct for r in rows if (not is_verified_solved(r)) and r.gap_pct is not None and math.isfinite(r.gap_pct)
        ]
        pdis = [r.primal_dual_integral for r in rows if r.primal_dual_integral is not None and math.isfinite(r.primal_dual_integral)]
        feas_found = sum(1 for r in rows if has_feasible_or_proven(r))
        pre_times = [r.presolve_s for r in rows if r.presolve_s is not None and math.isfinite(r.presolve_s)]
        node_vals = [r.nodes for r in rows if r.nodes is not None]
        lp_vals = [r.lp_iters for r in rows if r.lp_iters is not None]
        ips_vals = [v for r in rows if (v := lp_iters_per_sec(r)) is not None]

        scorecard[sname] = {
            "instances": n,
            "solved": solved,
            "solved_pct": round(100.0 * solved / n, 2) if n else 0.0,
            "failures": failures,
            "sgm_time_s": round(sgm, 4),
            "unsolved_gap_n": len(unsolved_gaps),
            "mean_unsolved_gap_pct": round(statistics.mean(unsolved_gaps), 3) if unsolved_gaps else None,
            "median_unsolved_gap_pct": round(statistics.median(unsolved_gaps), 3) if unsolved_gaps else None,
            "mean_pdi": round(statistics.mean(pdis), 4) if pdis else None,
            "feasible_found": feas_found,
            "checked_incumbents": sum(1 for r in rows if has_checked_incumbent(r)),
            "proofs_without_primal": sum(1 for r in rows if is_proof_without_primal(r)),
            "median_presolve_s": round(statistics.median(pre_times), 4) if pre_times else None,
            "total_presolve_s": round(sum(pre_times), 3) if pre_times else None,
            "total_nodes": sum(node_vals) if node_vals else None,
            "total_lp_iters": sum(lp_vals) if lp_vals else None,
            "mean_lp_iters_per_s": round(statistics.mean(ips_vals), 1) if ips_vals else None,
        }
    return scorecard


def compute_head_to_head(
    by_inst: dict[str, dict[str, bench.RunResult]],
    base_solver: str,
    rival: str,
) -> dict[str, dict[str, int]]:
    """Computes win/tie/loss counts for base_solver vs rival on solved time, final gap, and PDI."""
    wtl = {
        "solved_time": {"win": 0, "tie": 0, "loss": 0, "compared": 0},
        "final_gap": {"win": 0, "tie": 0, "loss": 0, "compared": 0},
        "pdi": {"win": 0, "tie": 0, "loss": 0, "compared": 0},
    }
    for inst, smap in sorted(by_inst.items()):
        if base_solver not in smap or rival not in smap:
            continue
        s = smap[base_solver]
        r = smap[rival]

        # 1. Solved time
        s_sol = is_verified_solved(s)
        r_sol = is_verified_solved(r)
        wtl["solved_time"]["compared"] += 1
        if s_sol and not r_sol:
            wtl["solved_time"]["win"] += 1
        elif r_sol and not s_sol:
            wtl["solved_time"]["loss"] += 1
        elif not s_sol and not r_sol:
            wtl["solved_time"]["tie"] += 1
        else:
            if abs(s.wall_time_s - r.wall_time_s) <= 0.05 or (s.wall_time_s <= 0.1 and r.wall_time_s <= 0.1):
                wtl["solved_time"]["tie"] += 1
            elif s.wall_time_s < r.wall_time_s / 1.1:
                wtl["solved_time"]["win"] += 1
            elif s.wall_time_s > r.wall_time_s * 1.1:
                wtl["solved_time"]["loss"] += 1
            else:
                wtl["solved_time"]["tie"] += 1

        # 2. Final gap
        sg = effective_gap_pct(s)
        rg = effective_gap_pct(r)
        wtl["final_gap"]["compared"] += 1
        if math.isinf(sg) and math.isinf(rg):
            wtl["final_gap"]["tie"] += 1
        elif math.isinf(rg) and not math.isinf(sg):
            wtl["final_gap"]["win"] += 1
        elif math.isinf(sg) and not math.isinf(rg):
            wtl["final_gap"]["loss"] += 1
        elif rg - sg > 0.1:
            wtl["final_gap"]["win"] += 1
        elif sg - rg > 0.1:
            wtl["final_gap"]["loss"] += 1
        else:
            wtl["final_gap"]["tie"] += 1

        # 3. Primal-dual integral
        if s.primal_dual_integral is not None and r.primal_dual_integral is not None:
            sp = s.primal_dual_integral
            rp = r.primal_dual_integral
            wtl["pdi"]["compared"] += 1
            if abs(sp - rp) <= 0.01:
                wtl["pdi"]["tie"] += 1
            elif sp < rp * 0.95:
                wtl["pdi"]["win"] += 1
            elif sp > rp * 1.05:
                wtl["pdi"]["loss"] += 1
            else:
                wtl["pdi"]["tie"] += 1

    return wtl


def is_loss_against(s: bench.RunResult, r: bench.RunResult) -> tuple[bool, float]:
    """Returns (lost, severity_score) when solver loses to rival (unsolved vs solved, >2x slower, or >1% worse gap)."""
    s_sol = is_verified_solved(s)
    r_sol = is_verified_solved(r)
    if r_sol and not s_sol:
        sg = effective_gap_pct(s)
        sev = 1000.0 + (500.0 if math.isinf(sg) else min(sg, 499.0))
        return True, sev
    if s_sol and r_sol:
        if s.wall_time_s > 2.0 * max(r.wall_time_s, 1e-6) and (s.wall_time_s - r.wall_time_s) >= 0.1:
            ratio = s.wall_time_s / max(r.wall_time_s, 0.01)
            return True, 100.0 + min(ratio, 500.0)
        return False, 0.0
    if not s_sol and not r_sol:
        sg = effective_gap_pct(s)
        rg = effective_gap_pct(r)
        if math.isinf(sg) and not math.isinf(rg):
            return True, 750.0
        if (not math.isinf(sg)) and (not math.isinf(rg)) and (sg - rg) > 1.0:
            return True, 200.0 + min(sg - rg, 500.0)
        if (s.primal is None) and (r.primal is not None):
            return True, 600.0
    return False, 0.0


def _finite_opt(val: float | None) -> float | None:
    if val is not None and math.isfinite(val):
        return val
    return None


def _root_bound(r: bench.RunResult) -> float | None:
    if r.root_bound_after_cuts is not None and math.isfinite(r.root_bound_after_cuts):
        return r.root_bound_after_cuts
    if r.root_lp_bound is not None and math.isfinite(r.root_lp_bound):
        return r.root_lp_bound
    if (r.nodes is None or r.nodes <= 1) and r.dual is not None and math.isfinite(r.dual):
        return r.dual
    return None


def classify_weak_root_subbucket(
    s: bench.RunResult,
    r: bench.RunResult,
) -> tuple[str, str]:
    """Splits a `weak_root_bound` diagnosis into `pre_cut_lag`, `separation_lag`, or `missing_root_snapshot`."""
    s_pre = _finite_opt(s.root_lp_bound)
    s_post = _finite_opt(s.root_bound_after_cuts)
    r_pre = _finite_opt(r.root_lp_bound)
    r_post = _finite_opt(r.root_bound_after_cuts)

    missing = [
        label
        for label, val in (
            ("s.root_lp", s_pre),
            ("s.root_after_cuts", s_post),
            ("r.root_lp", r_pre),
            ("r.root_after_cuts", r_post),
        )
        if val is None
    ]
    if missing:
        return (
            "missing_root_snapshot",
            f"missing {', '.join(missing)}",
        )

    assert s_pre is not None and s_post is not None and r_pre is not None and r_post is not None
    pre_lag = r_pre - s_pre
    sep_lag = (r_post - r_pre) - (s_post - s_pre)
    scale = max(1.0, abs(r_post), abs(s_post))
    pre_pct = pre_lag / scale * 100.0
    sep_pct = sep_lag / scale * 100.0
    detail = (
        f"pre_lag={pre_lag:.4g} ({pre_pct:+.2f}%), sep_lag={sep_lag:.4g} ({sep_pct:+.2f}%); "
        f"s={s_pre:.4g}->{s_post:.4g} vs r={r_pre:.4g}->{r_post:.4g}"
    )
    if pre_lag >= sep_lag:
        return ("pre_cut_lag", detail)
    return ("separation_lag", detail)


def classify_bottleneck(
    s: bench.RunResult,
    r: bench.RunResult,
    time_limit: float,
) -> tuple[str, str]:
    """Classifies the primary root-cause bottleneck for an instance where `solver` lost to `rival`.

    Returns `(bucket, reason)` where `bucket` is one of `BOTTLENECK_BUCKETS`.
    """
    # 1. presolve_slow
    if s.presolve_s is not None and math.isfinite(s.presolve_s):
        if s.presolve_s > 0.25 * time_limit:
            return (
                "presolve_slow",
                f"presolve={s.presolve_s:.2f}s (>25% of {time_limit:.1f}s limit; rival={r.presolve_s if r.presolve_s is not None else '-'}s)",
            )
        if r.presolve_s is not None and s.presolve_s > 3.0 * max(r.presolve_s, 0.05) and s.presolve_s > 0.5:
            return (
                "presolve_slow",
                f"presolve={s.presolve_s:.2f}s vs rival {r.presolve_s:.2f}s ({s.presolve_s / max(r.presolve_s, 0.01):.1f}x slower)",
            )

    # Compute dual/root/primal comparisons once
    s_rb = _root_bound(s)
    r_rb = _root_bound(r)
    if r_rb is None and is_verified_solved(r) and r.dual is not None and math.isfinite(r.dual):
        r_rb = r.dual

    root_rel_lag: float | None = None
    root_gap_closed_lag = False
    if s_rb is not None and r_rb is not None:
        scale = max(1.0, abs(r_rb), abs(s_rb))
        root_rel_lag = (r_rb - s_rb) / scale
        if r.primal is not None and math.isfinite(r.primal) and r.primal > s_rb + 1e-6:
            if (r_rb - s_rb) > 0.25 * (r.primal - s_rb):
                root_gap_closed_lag = True

    dual_rel_lag: float | None = None
    if s.dual is not None and r.dual is not None and math.isfinite(s.dual) and math.isfinite(r.dual):
        dscale = max(1.0, abs(r.dual), abs(s.dual))
        dual_rel_lag = (r.dual - s.dual) / dscale
    dual_competitive = (dual_rel_lag is not None and dual_rel_lag <= 0.01) or (
        root_rel_lag is not None and root_rel_lag <= 0.01 and (dual_rel_lag is None or dual_rel_lag <= 0.02)
    )

    primal_missing = (s.primal is None) and (r.primal is not None)
    primal_rel_lag: float | None = None
    if s.primal is not None and r.primal is not None and math.isfinite(s.primal) and math.isfinite(r.primal):
        pscale = max(1.0, abs(r.primal), abs(s.primal))
        primal_rel_lag = (s.primal - r.primal) / pscale

    # 2. weak_root_bound
    if root_rel_lag is not None and (root_rel_lag > 0.01 or root_gap_closed_lag):
        sub, sub_detail = classify_weak_root_subbucket(s, r)
        return (
            "weak_root_bound",
            f"[{sub}] root_bound={s_rb:.4g} vs rival={r_rb:.4g} (lag={root_rel_lag * 100:.2f}%; {sub_detail})",
        )
    if (
        s_rb is None
        and dual_rel_lag is not None
        and dual_rel_lag > 0.01
        and (s.nodes is None or s.nodes <= 1)
    ):
        sub, sub_detail = classify_weak_root_subbucket(s, r)
        return (
            "weak_root_bound",
            f"[{sub}] dual={s.dual:.4g} vs rival={r.dual:.4g} at root (lag={dual_rel_lag * 100:.2f}%; {sub_detail})",
        )

    # 3. weak_primal (when dual is competitive, or no feasible solution while dual is close)
    if primal_missing and dual_competitive:
        return (
            "weak_primal",
            f"no feasible sol (rival primal={r.primal:.4g}) while dual competitive (s={s.dual}, r={r.dual})",
        )
    if primal_rel_lag is not None and primal_rel_lag > 0.01 and dual_competitive:
        return (
            "weak_primal",
            f"primal={s.primal:.4g} vs rival={r.primal:.4g} (lag={primal_rel_lag * 100:.2f}%) with competitive dual",
        )

    # 4. slow_lp_throughput
    s_ips = lp_iters_per_sec(s)
    r_ips = lp_iters_per_sec(r)
    s_nodes = s.nodes if s.nodes is not None else 0
    r_nodes = r.nodes if r.nodes is not None else 0
    comparable_tree = (s_nodes <= max(50, 3 * max(r_nodes, 1))) or (s_nodes <= 1)
    if s_ips is not None and r_ips is not None and r_ips > 3.0 * s_ips and comparable_tree:
        return (
            "slow_lp_throughput",
            f"LP={s_ips:.0f} it/s vs rival={r_ips:.0f} it/s ({r_ips / s_ips:.1f}x slower; nodes s={s_nodes}, r={r_nodes})",
        )

    # 5. excess_nodes
    if s_nodes > max(10, 2 * max(r_nodes, 1)):
        return (
            "excess_nodes",
            f"nodes={s_nodes} vs rival={r_nodes} ({s_nodes / max(r_nodes, 1):.1f}x more nodes)",
        )

    # Fallbacks when strict thresholds didn't trip (e.g. partial telemetry or mixed slowdown)
    if primal_missing:
        return (
            "weak_primal",
            f"no feasible sol found (rival primal={r.primal:.4g})",
        )
    if primal_rel_lag is not None and primal_rel_lag > 0.01:
        return (
            "weak_primal",
            f"primal={s.primal:.4g} vs rival={r.primal:.4g} (lag={primal_rel_lag * 100:.2f}%)",
        )
    if dual_rel_lag is not None and dual_rel_lag > 0.01:
        sub, sub_detail = classify_weak_root_subbucket(s, r)
        return (
            "weak_root_bound",
            f"[{sub}] dual={s.dual:.4g} vs rival={r.dual:.4g} (lag={dual_rel_lag * 100:.2f}%; {sub_detail})",
        )
    if s_ips is not None and r_ips is not None and r_ips > 1.5 * s_ips:
        return (
            "slow_lp_throughput",
            f"LP={s_ips:.0f} it/s vs rival={r_ips:.0f} it/s ({r_ips / s_ips:.1f}x slower)",
        )
    return (
        "excess_nodes",
        f"nodes={s_nodes} vs rival={r_nodes}; time s={s.wall_time_s:.2f}s vs r={r.wall_time_s:.2f}s",
    )


def classify_failure_tags(
    s: bench.RunResult,
    r: bench.RunResult,
    time_limit: float,
) -> list[str]:
    """Assigns all applicable multi-label failure tags for a non-winning instance vs `rival`.

    Returns tags in canonical `FAILURE_TAGS` order so co-occurring causes (e.g.
    `missing_feasible` + `weak_root_separation` + `excess_nodes`) are never hidden
    under a single primary bucket.
    """
    tags: set[str] = set()

    # 1. Missing feasible solution / proof
    if (not has_feasible_or_proven(s)) and has_feasible_or_proven(r):
        tags.add("missing_feasible")
    elif s.primal is None and r.primal is not None:
        tags.add("missing_feasible")

    # 2. Weak primal incumbent quality (when both have finite primals)
    if (
        s.primal is not None
        and r.primal is not None
        and math.isfinite(s.primal)
        and math.isfinite(r.primal)
    ):
        pscale = max(1.0, abs(r.primal), abs(s.primal))
        if (s.primal - r.primal) / pscale > 0.01:
            tags.add("weak_primal")

    # 3. Root pre-cut lag and root separation lag (can co-occur!)
    s_pre = _finite_opt(s.root_lp_bound)
    s_post = _finite_opt(s.root_bound_after_cuts)
    r_pre = _finite_opt(r.root_lp_bound)
    r_post = _finite_opt(r.root_bound_after_cuts)

    if s_pre is not None and r_pre is not None:
        pre_scale = max(1.0, abs(r_pre), abs(s_pre))
        if (r_pre - s_pre) / pre_scale > 0.01:
            tags.add("weak_root_pre_cut")
    if s_pre is not None and s_post is not None and r_pre is not None and r_post is not None:
        sep_lag = (r_post - r_pre) - (s_post - s_pre)
        post_scale = max(1.0, abs(r_post), abs(s_post))
        if sep_lag / post_scale > 0.01:
            tags.add("weak_root_separation")
    else:
        s_rb = _root_bound(s)
        r_rb = _root_bound(r)
        if r_rb is None and is_verified_solved(r) and r.dual is not None and math.isfinite(r.dual):
            r_rb = r.dual
        if s_rb is not None and r_rb is not None:
            rb_scale = max(1.0, abs(r_rb), abs(s_rb))
            rb_lag = (r_rb - s_rb) / rb_scale
            gap_closed_lag = (
                r.primal is not None
                and math.isfinite(r.primal)
                and r.primal > s_rb + 1e-6
                and (r_rb - s_rb) > 0.25 * (r.primal - s_rb)
            )
            if rb_lag > 0.01 or gap_closed_lag:
                if s_post is not None and r_post is not None and "weak_root_pre_cut" not in tags:
                    tags.add("weak_root_separation")
                elif "weak_root_pre_cut" not in tags:
                    tags.add("weak_root_pre_cut")

    # 4. Excess B&B nodes
    s_nodes = s.nodes if s.nodes is not None else 0
    r_nodes = r.nodes if r.nodes is not None else 0
    if s_nodes > max(10, 2 * max(r_nodes, 1)):
        tags.add("excess_nodes")

    # 5. Slow LP throughput or root LP dominating time budget
    s_ips = lp_iters_per_sec(s)
    r_ips = lp_iters_per_sec(r)
    if s_ips is not None and r_ips is not None and r_ips > 3.0 * s_ips:
        tags.add("slow_lp")
    elif (
        s.root_lp_s is not None
        and math.isfinite(s.root_lp_s)
        and s.root_lp_s > 0.5 * time_limit
        and (r.root_lp_s is None or s.root_lp_s > 2.0 * max(r.root_lp_s, 0.1))
    ):
        tags.add("slow_lp")

    # 6. Presolve slow
    presolve_slow = False
    if s.presolve_s is not None and math.isfinite(s.presolve_s):
        if s.presolve_s > 0.25 * time_limit:
            presolve_slow = True
        elif r.presolve_s is not None and s.presolve_s > 3.0 * max(r.presolve_s, 0.05) and s.presolve_s > 0.5:
            presolve_slow = True
    if presolve_slow:
        tags.add("presolve_slow")

    # 7. Numerical / unknown status or missing dual bound before completing root
    if (
        is_failed(s)
        or s.status in ("UNKNOWN", "ERROR", "TIMEOUT", "INFEASIBLE_OR_UNBOUNDED")
        or (
            s.dual is None
            and r.dual is not None
            and (s.nodes is None or s.nodes == 0)
            and not presolve_slow
        )
    ):
        tags.add("numerical_unknown")

    # Fallback so every losing instance receives at least one tag aligned with primary bucket
    if not tags:
        primary, _ = classify_bottleneck(s, r, time_limit)
        if primary == "presolve_slow":
            tags.add("presolve_slow")
        elif primary == "weak_root_bound":
            sub, _ = classify_weak_root_subbucket(s, r)
            tags.add("weak_root_pre_cut" if sub == "pre_cut_lag" else "weak_root_separation")
        elif primary == "slow_lp_throughput":
            tags.add("slow_lp")
        elif primary == "excess_nodes":
            tags.add("excess_nodes")
        elif primary == "weak_primal":
            tags.add("missing_feasible" if s.primal is None else "weak_primal")
        else:
            tags.add("numerical_unknown")

    return [t for t in FAILURE_TAGS if t in tags]


def compute_tag_summary(pareto: dict[str, list[dict]]) -> tuple[dict[str, int], dict[str, int]]:
    """Computes per-tag counts and pairwise co-occurrence counts across all losing instances."""
    tag_counts: dict[str, int] = {t: 0 for t in FAILURE_TAGS}
    cooccur: dict[str, int] = defaultdict(int)
    for items in pareto.values():
        for it in items:
            it_tags = it.get("tags") or []
            for t in it_tags:
                if t in tag_counts:
                    tag_counts[t] += 1
            for i in range(len(it_tags)):
                for j in range(i + 1, len(it_tags)):
                    pair = f"{it_tags[i]} + {it_tags[j]}"
                    cooccur[pair] += 1
    sorted_cooccur = dict(sorted(cooccur.items(), key=lambda kv: (-kv[1], kv[0])))
    return tag_counts, sorted_cooccur


def compute_bottleneck_pareto(
    by_inst: dict[str, dict[str, bench.RunResult]],
    rivals: list[str],
    time_limit: float,
    ours_name: str | None = None,
) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = {b: [] for b in BOTTLENECK_BUCKETS}
    for inst, smap in sorted(by_inst.items()):
        if ours_name is not None:
            s = smap.get(ours_name)
        else:
            s = smap.get(bench.RUST_SOLVER_NAME) or smap.get("solver")
        if s is None:
            continue
        worst_rival: str | None = None
        worst_sev = 0.0
        for rname in rivals:
            r = smap.get(rname)
            if r is None:
                continue
            lost, sev = is_loss_against(s, r)
            if lost and sev > worst_sev:
                worst_sev = sev
                worst_rival = rname
        if worst_rival is None:
            continue
        r = smap[worst_rival]
        bucket, reason = classify_bottleneck(s, r, time_limit)
        subbucket = classify_weak_root_subbucket(s, r)[0] if bucket == "weak_root_bound" else None
        tags = classify_failure_tags(s, r, time_limit)
        buckets[bucket].append(
            {
                "instance": inst,
                "rival": worst_rival,
                "severity": worst_sev,
                "s_status": s.status,
                "r_status": r.status,
                "s_time": s.wall_time_s,
                "r_time": r.wall_time_s,
                "s_gap": effective_gap_pct(s),
                "r_gap": effective_gap_pct(r),
                "subbucket": subbucket,
                "tags": tags,
                "reason": reason,
            }
        )
    for b in buckets:
        buckets[b].sort(key=lambda x: (-x["severity"], x["instance"]))
    return buckets


def _fmt_opt(val: float | int | None, fmt: str, suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, float) and not math.isfinite(val):
        return "inf"
    return f"{format(val, fmt)}{suffix}"


def format_report(
    label: str,
    results: list[bench.RunResult],
    time_limit: float,
) -> tuple[str, dict]:
    lines: list[str] = []
    solvers = ordered_solvers(results)
    by_inst: dict[str, dict[str, bench.RunResult]] = defaultdict(dict)
    for r in results:
        by_inst[r.instance][r.solver] = r

    scorecard = compute_scorecard(results, time_limit)
    integrity_warnings = validate_unique_balanced_pairs(results)

    lines.append(f"## E2E Diagnostic Report: `{label}` (time_limit={time_limit:.1f}s, instances={len(by_inst)})")
    for w in integrity_warnings:
        lines.append(f"- WARNING: {w}")
    lines.append("")
    lines.append("### 1. Summary Scorecard")
    lines.append(
        "| Solver | Solved | Failures | SGM Time (10s) | Mean Unsolved Gap (n) | Median Unsolved Gap | "
        "Mean PDI | Feasible / Proven | Med / Total Presolve | Total Nodes | Total LP Iters | Mean LP It/s |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sname in solvers:
        sc = scorecard[sname]
        pre_str = (
            f"{sc['median_presolve_s']:.3f}s / {sc['total_presolve_s']:.2f}s"
            if sc["median_presolve_s"] is not None and sc["total_presolve_s"] is not None
            else "—"
        )
        mean_gap_str = (
            f"{sc['mean_unsolved_gap_pct']:.2f}% (n={sc['unsolved_gap_n']})"
            if sc["mean_unsolved_gap_pct"] is not None
            else "—"
        )
        lines.append(
            f"| `{sname}` | {sc['solved']}/{sc['instances']} ({sc['solved_pct']:.1f}%) | "
            f"{sc['failures']} | {sc['sgm_time_s']:.3f}s | "
            f"{mean_gap_str} | "
            f"{_fmt_opt(sc['median_unsolved_gap_pct'], '.2f', '%')} | "
            f"{_fmt_opt(sc['mean_pdi'], '.3f')} | "
            f"{sc['feasible_found']}/{sc['instances']} ({sc['checked_incumbents']}p+{sc['proofs_without_primal']}inf) | "
            f"{pre_str} | "
            f"{_fmt_opt(sc['total_nodes'], ',d')} | "
            f"{_fmt_opt(sc['total_lp_iters'], ',d')} | "
            f"{_fmt_opt(sc['mean_lp_iters_per_s'], ',.0f')} |"
        )

    # 1B. Paired Coverage & Common-Subset Unsolved Gap (valid pairs only)
    paired_all: dict[str, dict] = {}
    ours_name = next((s for s in solvers if bench.is_rust_solver_name(s)), None)
    rivals = [s for s in ("highs", "scip", "cbc") if s in solvers]
    if ours_name is not None and rivals:
        lines.append("")
        lines.append(
            f"### 1B. Paired Coverage & Common-Subset Gap (`{ours_name}` vs Rivals, valid pairs only)"
        )
        lines.append(
            "| Matchup | Valid Pairs | Both | Only Ours (p+inf) | Only Rival (p+inf) | Neither | "
            "Proofs Only Ours / Rival | Common Unsolved Gap (ours vs rival, n) | "
            "Gap Decomp (primal / dual pp) | Missing Gaps (ours / rival) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rival in rivals:
            pc = compute_paired_coverage(by_inst, ours_name, rival)
            paired_all[f"{ours_name}_vs_{rival}"] = pc
            if pc["common_unsolved_finite_gaps"] > 0:
                cg_str = (
                    f"{pc['common_mean_gap_ours_pct']:.2f}% vs "
                    f"{pc['common_mean_gap_rival_pct']:.2f}% (n={pc['common_unsolved_finite_gaps']})"
                )
            else:
                cg_str = "— (n=0)"
            if pc["gap_decomp_n"] > 0:
                gd_str = (
                    f"{pc['primal_contribution']:+.2f} / {pc['dual_contribution']:+.2f} "
                    f"(n={pc['gap_decomp_n']})"
                )
            else:
                gd_str = "— (n=0)"
            lines.append(
                f"| `{ours_name}` vs `{rival}` | {pc['valid_pairs']} | {pc['both_covered']} | "
                f"{pc['only_ours']} ({pc['only_ours_primal']}p+{pc['only_ours_proof_no_primal']}inf) | "
                f"{pc['only_rival']} ({pc['only_rival_primal']}p+{pc['only_rival_proof_no_primal']}inf) | "
                f"{pc['neither']} | {pc['proofs_only_ours']} / {pc['proofs_only_rival']} | "
                f"{cg_str} | {gd_str} | {pc['missing_gap_ours']} / {pc['missing_gap_rival']} |"
            )
        excluded_notes: list[str] = []
        for rival in rivals:
            for ex in paired_all[f"{ours_name}_vs_{rival}"]["excluded_failures"]:
                who = (
                    "both"
                    if ex["ours_failed"] and ex["rival_failed"]
                    else (ours_name if ex["ours_failed"] else rival)
                )
                excluded_notes.append(f"`{ex['instance']}` vs `{rival}` ({who} failed)")
        if excluded_notes:
            lines.append("")
            lines.append("Excluded failed pairs: " + ", ".join(excluded_notes) + ".")

    # 2. Head-to-head win/tie/loss matrix
    h2h_all: dict[str, dict] = {}
    if ours_name is not None and rivals:
        lines.append("")
        lines.append(f"### 2. Head-to-Head Matrix (`{ours_name}` vs Rivals: Win / Tie / Loss)")
        lines.append("| Matchup | Metric | Compared | Win | Tie | Loss |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        for rival in rivals:
            wtl = compute_head_to_head(by_inst, ours_name, rival)
            h2h_all[f"{ours_name}_vs_{rival}"] = wtl
            for mkey, mlabel in (
                ("solved_time", "Solved Time"),
                ("final_gap", "Final Gap"),
                ("pdi", "Primal-Dual Integral"),
            ):
                d = wtl[mkey]
                lines.append(
                    f"| `{ours_name}` vs `{rival}` | {mlabel} | {d['compared']} | "
                    f"{d['win']} | {d['tie']} | {d['loss']} |"
                )

    # 3. Automated Root-Cause Bottleneck Pareto
    pareto: dict[str, list[dict]] = {}
    pareto_counts: dict[str, int] = {}
    weak_root_breakdown: dict[str, int] = {sub: 0 for sub in WEAK_ROOT_SUBBUCKETS}
    failure_tag_counts: dict[str, int] = {t: 0 for t in FAILURE_TAGS}
    failure_tag_cooccurrence: dict[str, int] = {}
    if ours_name is not None and rivals:
        compare_rivals = [r for r in ("highs", "scip") if r in rivals] or rivals
        pareto = compute_bottleneck_pareto(by_inst, compare_rivals, time_limit, ours_name=ours_name)
        total_losses = sum(len(v) for v in pareto.values())
        pareto_counts = {b: len(pareto[b]) for b in BOTTLENECK_BUCKETS}
        weak_root_breakdown = {
            sub: sum(1 for it in pareto["weak_root_bound"] if it.get("subbucket") == sub)
            for sub in WEAK_ROOT_SUBBUCKETS
        }
        failure_tag_counts, failure_tag_cooccurrence = compute_tag_summary(pareto)

        lines.append("")
        lines.append(
            f"### 3. Automated Root-Cause Bottleneck Pareto "
            f"(losses vs {'/'.join(compare_rivals)}: {total_losses}/{len(by_inst)})"
        )
        lines.append("| Bucket | Count | Share |")
        lines.append("| :--- | ---: | ---: |")
        for b, items in sorted(pareto.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            share = (100.0 * len(items) / total_losses) if total_losses else 0.0
            lines.append(f"| `{b}` | {len(items)} | {share:.1f}% |")
            if b == "weak_root_bound" and items:
                for sub in WEAK_ROOT_SUBBUCKETS:
                    scnt = weak_root_breakdown[sub]
                    sshare = (100.0 * scnt / total_losses) if total_losses else 0.0
                    lines.append(f"|   ↳ `{sub}` | {scnt} | {sshare:.1f}% |")

        if total_losses > 0:
            lines.append("")
            lines.append("#### Multi-Label Failure Tags & Co-Occurrences")
            lines.append("| Failure Tag | Instances | Share of Losses |")
            lines.append("| :--- | ---: | ---: |")
            for tag, cnt in sorted(failure_tag_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if cnt == 0:
                    continue
                tshare = 100.0 * cnt / total_losses
                lines.append(f"| `{tag}` | {cnt} | {tshare:.1f}% |")
            if failure_tag_cooccurrence:
                lines.append("")
                lines.append("| Top Co-Occurring Tag Pairs | Count |")
                lines.append("| :--- | ---: |")
                for pair, cnt in list(failure_tag_cooccurrence.items())[:12]:
                    lines.append(f"| `{pair}` | {cnt} |")

        for b, items in sorted(pareto.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if not items:
                continue
            lines.append("")
            lines.append(f"#### Top {min(10, len(items))} Worst `{b}` Instances ({len(items)} total)")
            lines.append("| Instance | Rival | solver (Status / Time / Gap) | rival (Status / Time / Gap) | Tags | Primary Signal |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
            for it in items[:10]:
                sg_str = f"{it['s_gap']:.2f}%" if math.isfinite(it["s_gap"]) else "inf"
                rg_str = f"{it['r_gap']:.2f}%" if math.isfinite(it["r_gap"]) else "inf"
                tags_str = ", ".join(f"`{t}`" for t in (it.get("tags") or []))
                lines.append(
                    f"| `{it['instance']}` | `{it['rival']}` | "
                    f"{it['s_status']} / {it['s_time']:.2f}s / {sg_str} | "
                    f"{it['r_status']} / {it['r_time']:.2f}s / {rg_str} | "
                    f"{tags_str} | "
                    f"{it['reason']} |"
                )

    summary = {
        "label": label,
        "time_limit_s": time_limit,
        "instances": len(by_inst),
        "integrity_warnings": integrity_warnings,
        "scorecard": scorecard,
        "paired_coverage": paired_all,
        "head_to_head": h2h_all,
        "bottleneck_pareto": pareto_counts,
        "weak_root_breakdown": weak_root_breakdown,
        "failure_tag_counts": failure_tag_counts,
        "failure_tag_cooccurrence": failure_tag_cooccurrence,
    }
    return "\n".join(lines), summary


def should_merge_csvs(per_file: list[tuple[Path, list[bench.RunResult]]]) -> bool:
    if len(per_file) <= 1:
        return False
    seen: set[tuple[str, str]] = set()
    for _, rows in per_file:
        keys = {(r.instance, r.solver) for r in rows}
        if seen & keys:
            return False
        seen |= keys
    return True


def record_experiment(
    ledger_path: Path,
    exp_id: str,
    commit: str | None,
    note: str | None,
    csv_paths: list[Path],
    summaries: list[dict],
) -> None:
    if not commit:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=bench.ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    entry = {
        "experiment_id": exp_id,
        "timestamp": ts,
        "git_commit": commit,
        "note": note or "",
        "csvs": [bench._display_path(p) for p in csv_paths],
        "runs": summaries,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(entry) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="3-way end-to-end benchmark scorecard, head-to-head matrix, and bottleneck Pareto."
    )
    parser.add_argument("csvs", nargs="+", type=Path, help="One or more bench.py output CSV files.")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="Override time limit in seconds (auto-inferred per CSV if omitted).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the Markdown diagnostic report.",
    )
    parser.add_argument(
        "--record-experiment",
        type=str,
        default=None,
        metavar="ID",
        help="Append structured summary JSON line with this experiment ID to benchmarks/results/experiments.jsonl.",
    )
    parser.add_argument("--commit", type=str, default=None, help="Git commit SHA for --record-experiment.")
    parser.add_argument("--note", type=str, default=None, help="Human note for --record-experiment.")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=bench.BENCH_DIR / "results" / "experiments.jsonl",
        help="Path to experiments.jsonl ledger (default: benchmarks/results/experiments.jsonl).",
    )
    args = parser.parse_args()

    per_file: list[tuple[Path, list[bench.RunResult]]] = []
    for p in args.csvs:
        if not p.exists():
            print(f"error: CSV not found: {p}", file=sys.stderr)
            return 2
        per_file.append((p, load_csv_results(p)))

    report_parts: list[str] = []
    summaries: list[dict] = []

    if should_merge_csvs(per_file):
        merged = [r for _, rows in per_file for r in rows]
        tl = args.time_limit if args.time_limit is not None else infer_time_limit(merged)
        label = " + ".join(p.name for p, _ in per_file)
        md, summ = format_report(label, merged, tl)
        report_parts.append(md)
        summaries.append(summ)
    else:
        for p, rows in per_file:
            tl = args.time_limit if args.time_limit is not None else infer_time_limit(rows)
            md, summ = format_report(p.name, rows, tl)
            report_parts.append(md)
            summaries.append(summ)

    full_md = "\n\n---\n\n".join(report_parts) + "\n"
    print(full_md, end="")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(full_md, encoding="utf-8")

    if args.record_experiment:
        record_experiment(
            ledger_path=args.ledger,
            exp_id=args.record_experiment,
            commit=args.commit,
            note=args.note,
            csv_paths=args.csvs,
            summaries=summaries,
        )
        print(f"Recorded experiment '{args.record_experiment}' -> {args.ledger}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
