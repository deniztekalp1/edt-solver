#!/usr/bin/env python3
"""Identical-LP benchmark harness and independent synthetic LP basis generator.

Generates deterministic, MIPLIB-independent synthetic LP `.mps` test matrices across
structural families (dense-fill, block-diagonal/network, hyper-sparse, and bound-flip)
to calibrate LP simplex internals (e.g. dense vs hyper-sparse FTRAN/BTRAN crossovers)
without overfitting to MIPLIB, and compares root-LP solve time, iterations, iters/s,
and objective agreement between `solver` and `HiGHS`.

Subcommands:
    synth    Generate independent synthetic LP `.mps` suite + `manifest.json` (and optionally `--run`).
    compare  Compare `solver lp` vs `highs` on a list of `.mps`/`.mps.gz` files or a `manifest.json`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

ALL_FAMILIES = ("dense_fill", "block_diag", "hyper_sparse", "bound_flip")
OBJ_AGREE_REL_TOL = 1e-6


@dataclass
class SynthSpec:
    name: str
    family: str
    m: int
    n: int
    blocks: int
    coupling: float
    nnz_per_col: float
    bound_flip_potential: str  # "low" | "medium" | "high"
    seed_offset: int


def default_synth_specs(
    families: list[str],
    blocks: int = 8,
    coupling: float = 0.03,
    scale: str = "standard",
) -> list[SynthSpec]:
    """Returns deterministic structural LP specifications spanning the four matrix regimes."""
    specs: list[SynthSpec] = []
    if scale == "small":
        catalog: dict[str, list[SynthSpec]] = {
            "dense_fill": [
                SynthSpec("synth_dense_100", "dense_fill", 100, 200, 1, 0.0, 20.0, "low", 101),
            ],
            "block_diag": [
                SynthSpec(
                    "synth_block_500",
                    "block_diag",
                    500,
                    1000,
                    max(2, blocks),
                    max(0.0, min(0.1, coupling)),
                    3.0,
                    "medium",
                    201,
                ),
            ],
            "hyper_sparse": [
                SynthSpec("synth_hypersparse_2000", "hyper_sparse", 2000, 4000, 1, 0.0, 3.0, "low", 301),
            ],
            "bound_flip": [
                SynthSpec("synth_boundflip_300", "bound_flip", 300, 900, 1, 0.0, 4.0, "high", 401),
            ],
        }
    else:
        c = max(0.0, min(0.1, coupling))
        b_small = max(2, min(blocks, 6))
        b_large = max(2, blocks)
        catalog = {
            "dense_fill": [
                SynthSpec("synth_dense_120", "dense_fill", 120, 260, 1, 0.0, 24.0, "low", 101),
                SynthSpec("synth_dense_220", "dense_fill", 220, 460, 1, 0.0, 36.0, "low", 102),
            ],
            "block_diag": [
                SynthSpec("synth_block_600", "block_diag", 600, 1200, b_small, c, 3.0, "medium", 201),
                SynthSpec(
                    "synth_block_1500",
                    "block_diag",
                    1500,
                    3000,
                    b_large,
                    min(0.1, c * 1.5 if c > 0 else 0.05),
                    3.2,
                    "medium",
                    202,
                ),
            ],
            "hyper_sparse": [
                SynthSpec("synth_hypersparse_2000", "hyper_sparse", 2000, 4000, 1, 0.0, 2.5, "low", 301),
                SynthSpec("synth_hypersparse_5000", "hyper_sparse", 5000, 10000, 1, 0.0, 3.0, "low", 302),
            ],
            "bound_flip": [
                SynthSpec("synth_boundflip_400_med", "bound_flip", 400, 1200, 1, 0.0, 4.0, "medium", 401),
                SynthSpec("synth_boundflip_1200_high", "bound_flip", 1200, 3600, 1, 0.0, 3.5, "high", 402),
            ],
        }

    for fam in families:
        specs.extend(catalog.get(fam, []))
    return specs


def _generate_columns_and_senses(
    spec: SynthSpec,
    rng: random.Random,
) -> tuple[list[str], list[float], list[float], list[list[tuple[int, float]]]]:
    """Generates `(senses, obj, ub, cols)` for a feasible, bounded synthetic LP.

    `cols[j]` is a list of `(row_idx, coeff)` entries sorted by `row_idx`.
    """
    m, n = spec.m, spec.n
    cols: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    row_deg = [0] * m

    if spec.family == "dense_fill":
        senses = [rng.choice(["L", "G", "L", "E"]) for _ in range(m)]
        k = max(4, min(m, int(round(spec.nnz_per_col))))
        obj = [round(rng.uniform(-12.0, 12.0), 4) for _ in range(n)]
        ub = [round(rng.uniform(2.0, 15.0), 4) for _ in range(n)]
        for j in range(n):
            chosen = sorted(rng.sample(range(m), k))
            entries: list[tuple[int, float]] = []
            for r in chosen:
                val = round(rng.uniform(-4.0, 6.0), 4)
                if abs(val) < 0.15:
                    val = 1.0 if val >= 0 else -1.0
                entries.append((r, val))
                row_deg[r] += 1
            cols[j] = entries

    elif spec.family == "block_diag":
        n_blocks = max(2, spec.blocks)
        n_coupling_rows = max(0, int(round(m * spec.coupling)))
        n_block_rows = max(n_blocks, m - n_coupling_rows)
        n_coupling_rows = m - n_block_rows

        senses = ["E" if i % 3 == 0 else ("L" if i % 3 == 1 else "G") for i in range(n_block_rows)]
        senses.extend(["L"] * n_coupling_rows)
        obj = [round(rng.uniform(-8.0, 10.0), 4) for _ in range(n)]
        ub = [round(rng.uniform(1.0, 8.0), 4) for _ in range(n)]

        for j in range(n):
            b = (j * n_blocks) // n
            r_start = (b * n_block_rows) // n_blocks
            r_end = ((b + 1) * n_block_rows) // n_blocks
            block_len = max(1, r_end - r_start)
            # Network-like flow incidence (+1 / -1) plus optional resource row inside block
            r1 = r_start + rng.randrange(block_len)
            r2 = r_start + ((r1 - r_start + 1 + rng.randrange(max(1, block_len - 1))) % block_len)
            row_map: dict[int, float] = {}
            row_map[r1] = round(rng.uniform(0.5, 2.5), 4)
            if r2 != r1:
                row_map[r2] = -round(rng.uniform(0.5, 2.5), 4)
            if block_len >= 3 and rng.random() < 0.65:
                r3 = r_start + rng.randrange(block_len)
                if r3 not in row_map:
                    row_map[r3] = round(rng.uniform(0.5, 3.0), 4)
            if n_coupling_rows > 0 and rng.random() < max(0.05, spec.coupling * 2.5):
                rc = n_block_rows + rng.randrange(n_coupling_rows)
                row_map[rc] = round(rng.uniform(0.2, 2.0), 4)
            for r in sorted(row_map):
                cols[j].append((r, row_map[r]))
                row_deg[r] += 1

    elif spec.family == "hyper_sparse":
        senses = ["L" if i % 2 == 0 else "E" for i in range(m)]
        obj = [round(rng.uniform(-5.0, 8.0), 4) for _ in range(n)]
        ub = [round(rng.uniform(1.0, 10.0), 4) for _ in range(n)]
        window = max(6, min(32, m // 64 + 6))
        for j in range(n):
            center = (j * m) // n
            deg = rng.choice([2, 3, 3, 4]) if spec.nnz_per_col >= 2.8 else rng.choice([2, 2, 3, 3])
            row_set: set[int] = {center}
            attempts = 0
            while len(row_set) < min(deg, m) and attempts < 20:
                attempts += 1
                offset = rng.randint(-window, window)
                row_set.add((center + offset) % m)
            for idx_pos, r in enumerate(sorted(row_set)):
                sign = 1.0 if idx_pos % 2 == 0 else -1.0
                val = sign * round(rng.uniform(0.5, 3.0), 4)
                cols[j].append((r, val))
                row_deg[r] += 1

    elif spec.family == "bound_flip":
        # Tightly bounded variables with mixed objective costs and multi-var capacity/balance rows
        # to induce frequent dual-simplex bound-flipping ratio test steps.
        senses = ["E" if i % 4 == 0 else ("L" if i % 2 == 0 else "G") for i in range(m)]
        high = spec.bound_flip_potential == "high"
        obj = [round(rng.uniform(-6.0, 6.0), 4) for _ in range(n)]
        ub = [round(rng.uniform(0.25, 2.0) if high else rng.uniform(1.0, 6.0), 4) for _ in range(n)]
        deg_lo = 3 if high else 2
        deg_hi = 5 if high else 4
        window = max(12, min(64, m // 8 + 8))
        for j in range(n):
            center = (j * m) // n
            deg = rng.randint(deg_lo, deg_hi)
            row_set = {center}
            attempts = 0
            while len(row_set) < min(deg, m) and attempts < 24:
                attempts += 1
                row_set.add((center + rng.randint(-window, window)) % m)
            for r in sorted(row_set):
                val = round(rng.uniform(-3.0, 3.0), 4)
                if abs(val) < 0.2:
                    val = 0.5 if val >= 0 else -0.5
                cols[j].append((r, val))
                row_deg[r] += 1
    else:
        raise ValueError(f"Unknown synthetic LP family: {spec.family}")

    # Guarantee every row has degree >= 2 so no row is empty or trivially redundant.
    for r in range(m):
        while row_deg[r] < 2:
            j = (r * 2 + row_deg[r]) % n
            existing_rows = {rr for rr, _ in cols[j]}
            if r in existing_rows:
                j = (j + 1) % n
                existing_rows = {rr for rr, _ in cols[j]}
                if r in existing_rows:
                    break
            val = round(rng.uniform(0.5, 2.0), 4)
            cols[j].append((r, val))
            cols[j].sort(key=lambda pair: pair[0])
            row_deg[r] += 1

    return senses, obj, ub, cols


def generate_synthetic_lp_mps(spec: SynthSpec, out_path: Path, seed: int) -> dict:
    """Writes one deterministic feasible bounded synthetic LP `.mps` file and returns metadata."""
    rng = random.Random(seed * 10007 + spec.seed_offset)
    senses, obj, ub, cols = _generate_columns_and_senses(spec, rng)
    m, n = spec.m, spec.n

    # Construct strictly interior primal anchor x* in (0, ub) so feasibility & boundedness are guaranteed.
    x_star = [round(ub[j] * rng.uniform(0.2, 0.8), 4) for j in range(n)]
    act = [0.0] * m
    nnz = 0
    for j in range(n):
        xj = x_star[j]
        for r, val in cols[j]:
            act[r] += val * xj
            nnz += 1

    rhs: list[float] = []
    sense_counts = {"L": 0, "G": 0, "E": 0}
    for i, s in enumerate(senses):
        sense_counts[s] += 1
        if s == "E":
            rhs.append(round(act[i], 6))
        elif s == "L":
            margin = rng.uniform(0.05, 1.5) if spec.bound_flip_potential == "high" else rng.uniform(0.1, 3.0)
            rhs.append(round(act[i] + margin, 6))
        else:
            margin = rng.uniform(0.05, 1.5) if spec.bound_flip_potential == "high" else rng.uniform(0.1, 3.0)
            rhs.append(round(act[i] - margin, 6))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [f"NAME          {spec.name}", "ROWS", " N  OBJ"]
    for i, s in enumerate(senses):
        lines.append(f" {s}  R{i:06d}")

    lines.append("COLUMNS")
    for j in range(n):
        cname = f"C{j:06d}"
        if obj[j] != 0.0:
            lines.append(f"    {cname:<10s}OBJ       {obj[j]:.6g}")
        for r, val in cols[j]:
            lines.append(f"    {cname:<10s}R{r:06d}   {val:.6g}")

    lines.append("RHS")
    for i, b in enumerate(rhs):
        if b != 0.0:
            lines.append(f"    RHS1      R{i:06d}   {b:.6g}")

    lines.append("BOUNDS")
    for j in range(n):
        lines.append(f" UP BND1      C{j:06d}   {ub[j]:.6g}")
    lines.append("ENDATA")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "name": spec.name,
        "file": out_path.name,
        "family": spec.family,
        "m": m,
        "n": n,
        "nnz": nnz,
        "density": round(nnz / max(1, m * n), 6),
        "nnz_per_col": round(nnz / max(1, n), 3),
        "blocks": spec.blocks,
        "coupling": spec.coupling,
        "bound_flip_potential": spec.bound_flip_potential,
        "sense_counts": sense_counts,
    }


def generate_synth_suite(
    out_dir: Path,
    seed: int = 42,
    families: list[str] | None = None,
    blocks: int = 8,
    coupling: float = 0.03,
    scale: str = "standard",
) -> dict:
    """Generates the synthetic LP suite into `out_dir` and writes `manifest.json`."""
    fams = families if families else list(ALL_FAMILIES)
    specs = default_synth_specs(fams, blocks=blocks, coupling=coupling, scale=scale)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for spec in specs:
        mps_path = out_dir / f"{spec.name}.mps"
        rec = generate_synthetic_lp_mps(spec, mps_path, seed=seed)
        records.append(rec)

    manifest = {
        "seed": seed,
        "scale": scale,
        "families": fams,
        "instances": records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def relax_mps_to_lp(src: Path, dst: Path) -> Path:
    """Writes an LP-relaxed copy of an `.mps` or `.mps.gz` file by stripping integrality markers/bounds."""
    if src.suffix == ".gz":
        raw = gzip.open(src, "rt", encoding="utf-8", errors="replace").read()
    else:
        raw = src.read_text(encoding="utf-8", errors="replace")

    out_lines: list[str] = []
    in_bounds = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("*"):
            out_lines.append(line)
            continue
        if not line[0].isspace():
            in_bounds = stripped.upper().startswith("BOUNDS")
            out_lines.append(line)
            continue
        if "'MARKER'" in line and ("'INTORG'" in line or "'INTEND'" in line):
            continue
        if in_bounds:
            toks = stripped.split()
            if toks:
                btype = toks[0].upper()
                if btype == "BV" and len(toks) >= 3:
                    out_lines.append(f" UP {toks[1]:<10s}{toks[2]:<10s}1.0")
                    continue
                if btype == "UI" and len(toks) >= 4:
                    out_lines.append(f" UP {toks[1]:<10s}{toks[2]:<10s}{toks[3]}")
                    continue
                if btype == "LI" and len(toks) >= 4:
                    out_lines.append(f" LO {toks[1]:<10s}{toks[2]:<10s}{toks[3]}")
                    continue
        out_lines.append(line)

    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst


_RE_SOLVER_LP = re.compile(
    r"status=(\S+)\s+obj=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf|-inf|nan)\s+"
    r"safe_dual=(\S+)\s+iters=(\d+)\s+time=([0-9.]+)s"
)


def parse_solver_lp_output(out: str) -> dict:
    m = _RE_SOLVER_LP.search(out)
    if not m:
        return {
            "status": "ERROR",
            "obj": None,
            "safe_dual": None,
            "iters": None,
            "time_s": None,
        }
    status_raw = m.group(1)
    status_map = {
        "Optimal": "OPTIMAL",
        "Infeasible": "INFEASIBLE",
        "Unbounded": "UNBOUNDED",
        "TimeLimit": "TIME_LIMIT",
        "IterationLimit": "ITERATION_LIMIT",
        "DualCutoff": "DUAL_CUTOFF",
        "NumericalError": "NUMERICAL_ERROR",
    }
    status = status_map.get(status_raw, status_raw.upper())
    obj_val = bench._parse_finite_float(m.group(2))
    safe_raw = m.group(3)
    safe_dual: float | None = None
    if safe_raw.startswith("Some(") and safe_raw.endswith(")"):
        safe_dual = bench._parse_finite_float(safe_raw[5:-1])
    return {
        "status": status,
        "obj": obj_val,
        "safe_dual": safe_dual,
        "iters": int(m.group(4)),
        "time_s": float(m.group(5)),
    }


def run_solver_lp(mps: Path, solver_bin: Path, time_limit: float, seed: int) -> dict:
    cmd = [
        str(solver_bin),
        "lp",
        str(mps),
        "--time-limit",
        str(time_limit),
        "--seed",
        str(seed),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=max(time_limit + 30.0, 35.0),
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "TIMEOUT",
            "obj": None,
            "safe_dual": None,
            "iters": None,
            "time_s": time.perf_counter() - t0,
        }
    elapsed = time.perf_counter() - t0
    parsed = parse_solver_lp_output(proc.stdout + "\n" + proc.stderr)
    if parsed["time_s"] is None:
        parsed["time_s"] = elapsed
    return parsed


def parse_highs_lp_output(out: str, elapsed_s: float) -> dict:
    status = "UNKNOWN"
    m_ms = re.search(r"Model status\s*:\s*(.+)", out)
    if not m_ms:
        m_ms = re.search(r"^\s*Status\s+(.+?)\s*$", out, re.MULTILINE)
    if m_ms:
        status = bench.parse_highs_model_status(m_ms.group(1))
    obj: float | None = None
    for pat in (
        r"Objective value\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        r"^\s*Primal bound\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    ):
        m_obj = re.search(pat, out, re.MULTILINE)
        if m_obj:
            obj = bench._parse_finite_float(m_obj.group(1))
            break
    iters: int | None = None
    m_it = re.search(r"(?:Simplex|LP)\s+iterations\s*:?\s*(\d+)", out)
    if m_it:
        iters = int(m_it.group(1))
    time_s: float | None = None
    m_t = re.search(r"HiGHS run time\s*:\s*([0-9.]+)", out)
    if not m_t:
        m_t = re.search(r"^\s*Timing\s+([0-9.]+)\s*$", out, re.MULTILINE)
    if m_t:
        time_s = float(m_t.group(1))
    return {
        "status": status,
        "obj": obj,
        "iters": iters,
        "time_s": time_s if time_s is not None else elapsed_s,
    }


def run_highs_lp(
    mps: Path,
    time_limit: float,
    seed: int,
    highs_presolve: str = "off",
) -> dict:
    with tempfile.TemporaryDirectory(prefix="bench_lp_highs_") as td:
        wd = Path(td)
        if shutil.which("highs") is not None:
            opt_file = wd / "highs_lp.opt"
            opt_file.write_text(f"presolve = {highs_presolve}\n", encoding="utf-8")
            cmd = [
                "highs",
                "--model_file",
                str(mps),
                "--time_limit",
                str(time_limit),
                "--threads",
                "1",
                "--random_seed",
                str(seed),
                "--options_file",
                str(opt_file),
            ]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=wd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=max(time_limit + 30.0, 35.0),
                )
            except subprocess.TimeoutExpired:
                return {"status": "TIMEOUT", "obj": None, "iters": None, "time_s": time.perf_counter() - t0}
            elapsed = time.perf_counter() - t0
            return parse_highs_lp_output(proc.stdout + "\n" + proc.stderr, elapsed)

        import highspy  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", int(seed))
        h.setOptionValue("presolve", highs_presolve)
        h.readModel(str(mps))
        h.run()
        elapsed = time.perf_counter() - t0
        info = h.getInfo()
        status = bench.parse_highs_model_status(h.modelStatusToString(h.getModelStatus()))
        obj = (
            float(info.objective_function_value)
            if math.isfinite(info.objective_function_value)
            else None
        )
        iters = int(info.simplex_iteration_count) if getattr(info, "simplex_iteration_count", -1) >= 0 else None
        return {"status": status, "obj": obj, "iters": iters, "time_s": elapsed}


def check_lp_objective_agreement(
    obj_solver: float | None,
    obj_highs: float | None,
    rel_tol: float = OBJ_AGREE_REL_TOL,
) -> tuple[bool | None, float | None, float | None]:
    """Checks `|obj_solver - obj_highs| <= rel_tol * (1 + |obj|)`."""
    if obj_solver is None or obj_highs is None:
        return None, None, None
    if not (math.isfinite(obj_solver) and math.isfinite(obj_highs)):
        return False, None, None
    abs_diff = abs(obj_solver - obj_highs)
    scale = 1.0 + max(abs(obj_solver), abs(obj_highs))
    rel_diff = abs_diff / scale
    return abs_diff <= rel_tol * scale, abs_diff, rel_diff


def compare_lp_instances(
    mps_paths: list[Path],
    solver_bin: Path,
    time_limit: float = 30.0,
    seed: int = 42,
    relax: bool = False,
    highs_presolve: str = "off",
    meta_by_name: dict[str, dict] | None = None,
) -> dict:
    rows: list[dict] = []
    meta_by_name = meta_by_name or {}
    with tempfile.TemporaryDirectory(prefix="bench_lp_relax_") as td:
        td_path = Path(td)
        for idx, mps in enumerate(mps_paths):
            inst = bench.instance_name(mps)
            run_path = mps
            if relax:
                run_path = relax_mps_to_lp(mps, td_path / f"{idx:04d}_{inst}.mps")
            s_res = run_solver_lp(run_path, solver_bin=solver_bin, time_limit=time_limit, seed=seed)
            h_res = run_highs_lp(run_path, time_limit=time_limit, seed=seed, highs_presolve=highs_presolve)

            s_ips = (
                round(s_res["iters"] / max(s_res["time_s"], 1e-6), 1)
                if s_res["iters"] is not None and s_res["time_s"] is not None and s_res["iters"] > 0
                else None
            )
            h_ips = (
                round(h_res["iters"] / max(h_res["time_s"], 1e-6), 1)
                if h_res["iters"] is not None and h_res["time_s"] is not None and h_res["iters"] > 0
                else None
            )
            agree, abs_diff, rel_diff = check_lp_objective_agreement(s_res["obj"], h_res["obj"])
            time_ratio = (
                round(s_res["time_s"] / max(h_res["time_s"], 1e-6), 3)
                if s_res["time_s"] is not None and h_res["time_s"] is not None
                else None
            )
            ips_ratio = (
                round(s_ips / max(h_ips, 1e-6), 3)
                if s_ips is not None and h_ips is not None
                else None
            )
            meta = meta_by_name.get(inst, {})
            rows.append(
                {
                    "instance": inst,
                    "family": meta.get("family"),
                    "m": meta.get("m"),
                    "n": meta.get("n"),
                    "nnz": meta.get("nnz"),
                    "solver_status": s_res["status"],
                    "solver_obj": s_res["obj"],
                    "solver_safe_dual": s_res.get("safe_dual"),
                    "solver_iters": s_res["iters"],
                    "solver_time_s": round(s_res["time_s"], 6) if s_res["time_s"] is not None else None,
                    "solver_iters_per_s": s_ips,
                    "highs_status": h_res["status"],
                    "highs_obj": h_res["obj"],
                    "highs_iters": h_res["iters"],
                    "highs_time_s": round(h_res["time_s"], 6) if h_res["time_s"] is not None else None,
                    "highs_iters_per_s": h_ips,
                    "obj_abs_diff": abs_diff,
                    "obj_rel_diff": rel_diff,
                    "obj_agree": agree,
                    "time_ratio_s_over_h": time_ratio,
                    "ips_ratio_s_over_h": ips_ratio,
                }
            )

    s_times = [r["solver_time_s"] for r in rows if r["solver_time_s"] is not None]
    h_times = [r["highs_time_s"] for r in rows if r["highs_time_s"] is not None]
    s_ips_vals = [r["solver_iters_per_s"] for r in rows if r["solver_iters_per_s"] is not None]
    h_ips_vals = [r["highs_iters_per_s"] for r in rows if r["highs_iters_per_s"] is not None]
    agreed = sum(1 for r in rows if r["obj_agree"] is True)
    disagreed = sum(1 for r in rows if r["obj_agree"] is False)
    return {
        "seed": seed,
        "time_limit_s": time_limit,
        "relax": relax,
        "highs_presolve": highs_presolve,
        "instances": len(rows),
        "obj_agreed": agreed,
        "obj_disagreed": disagreed,
        "solver_sgm_time_s": round(bench.shifted_geom_mean(s_times, shift=1.0), 4) if s_times else None,
        "highs_sgm_time_s": round(bench.shifted_geom_mean(h_times, shift=1.0), 4) if h_times else None,
        "solver_median_ips": round(statistics.median(s_ips_vals), 1) if s_ips_vals else None,
        "highs_median_ips": round(statistics.median(h_ips_vals), 1) if h_ips_vals else None,
        "rows": rows,
    }


def format_compare_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append(
        f"## Root-LP Comparison (`edt-solver` vs `HiGHS`, n={report['instances']}, "
        f"highs_presolve={report['highs_presolve']}, relax={report['relax']})"
    )
    lines.append(
        f"- Objective agreement: **{report['obj_agreed']}** agreed / **{report['obj_disagreed']}** disagreed "
        f"(tol=`1e-6 * (1 + |obj|)`)"
    )
    lines.append(
        f"- SGM time (shift=1s): `edt-solver`={report['solver_sgm_time_s']}s vs `highs`={report['highs_sgm_time_s']}s | "
        f"Median LP it/s: `edt-solver`={report['solver_median_ips']} vs `highs`={report['highs_median_ips']}"
    )
    lines.append("")
    lines.append(
        "| Instance | Family | edt-solver Status / Time / Iters / It/s | highs Status / Time / Iters / It/s | Obj Agree | Rel Diff | Time Ratio |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :---: | ---: | ---: |")
    for r in report["rows"]:
        s_str = (
            f"{r['solver_status']} / {r['solver_time_s']}s / {r['solver_iters']} / {r['solver_iters_per_s']}"
        )
        h_str = (
            f"{r['highs_status']} / {r['highs_time_s']}s / {r['highs_iters']} / {r['highs_iters_per_s']}"
        )
        ag_str = "PASS" if r["obj_agree"] is True else ("FAIL" if r["obj_agree"] is False else "—")
        rd_str = f"{r['obj_rel_diff']:.2e}" if r["obj_rel_diff"] is not None else "—"
        tr_str = f"{r['time_ratio_s_over_h']:.2f}x" if r["time_ratio_s_over_h"] is not None else "—"
        lines.append(
            f"| `{r['instance']}` | `{r['family'] or '—'}` | {s_str} | {h_str} | {ag_str} | {rd_str} | {tr_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic LP basis generator and identical-LP `edt-solver` vs `HiGHS` comparator."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_synth = sub.add_parser("synth", help="Generate independent synthetic LP `.mps` suite + manifest.json")
    p_synth.add_argument("--out", type=Path, default=Path("/tmp/synth_lp_suite"))
    p_synth.add_argument("--seed", type=int, default=42)
    p_synth.add_argument(
        "--families",
        type=str,
        default=",".join(ALL_FAMILIES),
        help=f"Comma-separated families from: {', '.join(ALL_FAMILIES)}",
    )
    p_synth.add_argument("--blocks", type=int, default=8, help="Block count for block_diag family.")
    p_synth.add_argument(
        "--coupling",
        type=float,
        default=0.03,
        help="Inter-block coupling fraction [0.0..0.1] for block_diag family.",
    )
    p_synth.add_argument("--scale", choices=["small", "standard"], default="standard")
    p_synth.add_argument("--run", action="store_true", help="Benchmark `edt-solver` vs `highs` on generated suite.")
    p_synth.add_argument("--solver-bin", type=Path, default=bench.RUST_SOLVER_BIN)
    p_synth.add_argument("--time-limit", type=float, default=30.0)
    p_synth.add_argument("--highs-presolve", choices=["off", "on"], default="off")

    p_cmp = sub.add_parser("compare", help="Compare root-LP solve time, iterations, it/s, and objective agreement.")
    p_cmp.add_argument("mps", nargs="*", type=Path, help="Input `.mps` or `.mps.gz` files.")
    p_cmp.add_argument("--manifest", type=Path, default=None, help="Optional synth `manifest.json` path.")
    p_cmp.add_argument("--solver-bin", type=Path, default=bench.RUST_SOLVER_BIN)
    p_cmp.add_argument("--time-limit", type=float, default=30.0)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--relax", action="store_true", help="Strip integrality to compare pure LP relaxations.")
    p_cmp.add_argument("--highs-presolve", choices=["off", "on"], default="off")
    p_cmp.add_argument("--json-out", type=Path, default=None)
    p_cmp.add_argument("--md-out", type=Path, default=None)

    args = parser.parse_args()

    if args.cmd == "synth":
        fams = [f.strip() for f in args.families.split(",") if f.strip()]
        invalid = [f for f in fams if f not in ALL_FAMILIES]
        if invalid:
            print(f"error: unknown families {invalid}; valid: {list(ALL_FAMILIES)}", file=sys.stderr)
            return 2
        manifest = generate_synth_suite(
            out_dir=args.out,
            seed=args.seed,
            families=fams,
            blocks=args.blocks,
            coupling=args.coupling,
            scale=args.scale,
        )
        print(
            f"Generated {len(manifest['instances'])} synthetic LP instances in {args.out} "
            f"(seed={args.seed}, manifest={args.out / 'manifest.json'})"
        )
        for rec in manifest["instances"]:
            print(
                f"  - {rec['name']:<26s} family={rec['family']:<12s} "
                f"m={rec['m']:<5d} n={rec['n']:<5d} nnz={rec['nnz']:<7d} "
                f"nnz/col={rec['nnz_per_col']:<5.2f} blocks={rec['blocks']} coupling={rec['coupling']}"
            )
        if args.run:
            mps_paths = [args.out / rec["file"] for rec in manifest["instances"]]
            meta_map = {rec["name"]: rec for rec in manifest["instances"]}
            report = compare_lp_instances(
                mps_paths=mps_paths,
                solver_bin=args.solver_bin,
                time_limit=args.time_limit,
                seed=args.seed,
                relax=False,
                highs_presolve=args.highs_presolve,
                meta_by_name=meta_map,
            )
            md = format_compare_markdown(report)
            print("\n" + md, end="")
            (args.out / "compare.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            (args.out / "compare.md").write_text(md, encoding="utf-8")
        return 0

    if args.cmd == "compare":
        mps_paths: list[Path] = list(args.mps)
        meta_map: dict[str, dict] = {}
        if args.manifest is not None:
            mdata = json.loads(args.manifest.read_text(encoding="utf-8"))
            base = args.manifest.parent
            for rec in mdata.get("instances", []):
                mps_paths.append(base / rec["file"])
                meta_map[rec["name"]] = rec
        if not mps_paths:
            print("error: provide one or more `.mps` paths or `--manifest`", file=sys.stderr)
            return 2
        report = compare_lp_instances(
            mps_paths=mps_paths,
            solver_bin=args.solver_bin,
            time_limit=args.time_limit,
            seed=args.seed,
            relax=args.relax,
            highs_presolve=args.highs_presolve,
            meta_by_name=meta_map,
        )
        md = format_compare_markdown(report)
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
