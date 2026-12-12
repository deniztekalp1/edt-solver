#!/usr/bin/env python3
"""MIPLIB 2017 benchmark, verification, and baseline runner for `solver`.

Commands:
  build-solchecker  Download and compile MIPLIB 2017's official C++ solchecker.
  fetch             Download and cache `.mps.gz` instances for a tier (1, 2, or 3).
  run               Run one or more solvers on a tier, verify every answer, and
                    print Mittelmann-standard metrics (solved, failures, SGM time, gap).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
MANIFEST_DIR = BENCH_DIR / "manifests"
FIXTURE_DIR = BENCH_DIR / "tier0_fixtures"
REGRESSION_DIR = ROOT / "tests" / "regressions"
CACHE_DIR = BENCH_DIR / "cache" / "instances"
TOOLS_DIR = BENCH_DIR / "tools"
SOLCHECKER_BIN = TOOLS_DIR / "bin" / "solchecker"
SOLU_FILE = MANIFEST_DIR / "miplib2017-v38.solu"
RUST_SOLVER_BIN = ROOT / "target" / "release" / "solver"

MIPLIB_INSTANCE_BASE = "https://miplib.zib.de/WebData/instances"
SOLCHECKER_ZIP_URL = "https://miplib.zib.de/downloads/miplib2017-testscript-v1.0.4.zip"

TIER_MANIFESTS = {
    1: MANIFEST_DIR / "tier1_dev20.txt",
    2: MANIFEST_DIR / "tier2_benchmark240.txt",
    3: MANIFEST_DIR / "tier3_holdout100.txt",
}

FEAS_TOL = 1e-6
OBJ_REL_TOL = 1e-4
OBJ_ABS_TOL = 1e-6


@dataclass
class SoluEntry:
    kind: str  # "opt", "best", "inf", "unbd", "unkn"
    value: float | None


@dataclass
class RunResult:
    instance: str
    solver: str
    status: str
    primal: float | None
    dual: float | None
    gap_pct: float | None
    nodes: int | None
    wall_time_s: float
    check_ok: bool
    solchecker_ok: bool | None
    solu_ok: bool
    errors: list[str]


def parse_solu(path: Path) -> dict[str, SoluEntry]:
    entries: dict[str, SoluEntry] = {}
    if not path.exists():
        return entries
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        tag, name = parts[0], parts[1]
        if tag == "=opt=" and len(parts) >= 3:
            entries[name] = SoluEntry("opt", float(parts[2]))
        elif tag == "=best=" and len(parts) >= 3:
            entries[name] = SoluEntry("best", float(parts[2]))
        elif tag == "=inf=":
            entries[name] = SoluEntry("inf", None)
        elif tag == "=unbd=":
            entries[name] = SoluEntry("unbd", None)
        else:
            entries[name] = SoluEntry("unkn", None)
    return entries


def build_solchecker() -> None:
    if SOLCHECKER_BIN.exists():
        print(f"solchecker already built at {SOLCHECKER_BIN}")
        return
    src_dir = TOOLS_DIR / "src"
    bin_dir = TOOLS_DIR / "bin"
    src_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)
    zip_path = src_dir / "miplib2017-testscript.zip"
    if not zip_path.exists():
        print(f"Downloading {SOLCHECKER_ZIP_URL} ...")
        urllib.request.urlretrieve(SOLCHECKER_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(src_dir)

    checker_dirs = list(src_dir.rglob("checker"))
    checker_dir = next((d for d in checker_dirs if d.is_dir() and (d / "Makefile").exists()), None)
    if checker_dir is None:
        raise RuntimeError(f"Could not locate checker/Makefile inside {src_dir}")

    print(f"Compiling MIPLIB solchecker in {checker_dir} ...")
    make_cmd = ["make", "CXX=c++", "LINKCXX=c++"]
    if Path("/opt/homebrew/include/gmp.h").exists():
        make_cmd.extend(["USRCXXFLAGS=-I/opt/homebrew/include", "USRLDFLAGS=-L/opt/homebrew/lib"])
    subprocess.run(make_cmd, cwd=checker_dir, check=True)
    built = list((checker_dir / "bin").glob("solchecker*"))
    if not built:
        raise RuntimeError(f"solchecker binary not found in {checker_dir / 'bin'}")
    shutil.copy2(built[0], SOLCHECKER_BIN)
    SOLCHECKER_BIN.chmod(0o755)
    print(f"Installed MIPLIB solchecker -> {SOLCHECKER_BIN}")


def fetch_tier(tier: int, jobs: int = 4) -> list[Path]:
    manifest = TIER_MANIFESTS.get(tier)
    if manifest is None or not manifest.exists():
        raise RuntimeError(f"Manifest not found for tier {tier}: {manifest}")
    names = [line.strip() for line in manifest.read_text().splitlines() if line.strip() and not line.startswith("#")]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _download(fname: str) -> Path:
        dest = CACHE_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        url = f"{MIPLIB_INSTANCE_BASE}/{fname}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        return dest

    missing = [n for n in names if not (CACHE_DIR / n).exists()]
    if missing:
        print(f"Fetching {len(missing)}/{len(names)} Tier {tier} instances from MIPLIB 2017 ...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(_download, missing))
    return [CACHE_DIR / n for n in names]


def generate_tier0_random_milps(out_dir: Path, count: int = 16, seed: int = 2026) -> list[Path]:
    """Generates repeatable small MILPs (binary, integer, mixed, tight) for Tier 0 fuzzing."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for idx in range(count):
        name = f"fuzz_milp_{idx:02d}"
        n_vars = rng.randint(6, 12)
        n_rows = rng.randint(4, 8)
        n_int = rng.randint(n_vars // 2, n_vars)
        # Pick a guaranteed feasible anchor point on most instances so we test real optima too.
        ensure_feas = idx % 5 != 4
        anchor = [
            float(rng.randint(0, 1)) if j < n_int else round(rng.uniform(0.0, 3.0), 2)
            for j in range(n_vars)
        ]

        lines = [f"NAME          {name}", "ROWS", " N  obj"]
        senses = [rng.choice(["L", "G"]) for _ in range(n_rows)]
        for i, s in enumerate(senses):
            lines.append(f" {s}  r{i}")

        lines.append("COLUMNS")
        mat = [[0.0] * n_vars for _ in range(n_rows)]
        obj = [round(rng.uniform(-10.0, 10.0), 2) for _ in range(n_vars)]
        for i in range(n_rows):
            for j in range(n_vars):
                if rng.random() < 0.65:
                    mat[i][j] = round(rng.uniform(-5.0, 8.0), 2)

        lines.append("    MARK0000  'MARKER'                 'INTORG'")
        for j in range(n_int):
            vname = f"x{j}"
            lines.append(f"    {vname:<10s}obj       {obj[j]:.2f}")
            for i in range(n_rows):
                if mat[i][j] != 0.0:
                    lines.append(f"    {vname:<10s}{f'r{i}':<10s}{mat[i][j]:.2f}")
        lines.append("    MARK0001  'MARKER'                 'INTEND'")
        for j in range(n_int, n_vars):
            vname = f"y{j}"
            lines.append(f"    {vname:<10s}obj       {obj[j]:.2f}")
            for i in range(n_rows):
                if mat[i][j] != 0.0:
                    lines.append(f"    {vname:<10s}{f'r{i}':<10s}{mat[i][j]:.2f}")

        lines.append("RHS")
        for i, s in enumerate(senses):
            act = sum(mat[i][j] * anchor[j] for j in range(n_vars))
            if ensure_feas:
                margin = round(rng.uniform(0.0, 4.0), 2)
                rhs = act + margin if s == "L" else act - margin
            else:
                rhs = round(rng.uniform(-5.0, 5.0), 2)
            lines.append(f"    rhs1      {f'r{i}':<10s}{rhs:.2f}")

        lines.append("BOUNDS")
        for j in range(n_int):
            if idx % 3 == 0:
                lines.append(f" UI bnd1      x{j:<9d} 3")
            else:
                lines.append(f" BV bnd1      x{j}")
        for j in range(n_int, n_vars):
            lines.append(f" UP bnd1      y{j:<9d} 5.0")
        lines.append("ENDATA\n")

        path = out_dir / f"{name}.mps"
        path.write_text("\n".join(lines))
        paths.append(path)

    return paths


def instance_name(path: Path) -> str:
    n = path.name
    if n.endswith(".mps.gz"):
        return n[:-7]
    if n.endswith(".mps"):
        return n[:-4]
    return path.stem


def write_miplib_sol(dest: Path, obj: float | None, values: dict[str, float]) -> None:
    lines: list[str] = []
    if obj is not None:
        lines.append(f"=obj= {obj:.15e}")
    for var, val in values.items():
        if val != 0.0:
            lines.append(f"{var} {val:.15e}")
    dest.write_text("\n".join(lines) + "\n")


def run_rust_solver(mps: Path, time_limit: float, seed: int, workdir: Path) -> tuple[dict, Path | None]:
    if not RUST_SOLVER_BIN.exists():
        raise RuntimeError(f"Rust solver binary missing at {RUST_SOLVER_BIN}; run `cargo build --release`")
    sol_path = workdir / "solver.sol"
    json_path = workdir / "solver.json"
    cmd = [
        str(RUST_SOLVER_BIN),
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
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    if not json_path.exists():
        return (
            {
                "status": "ERROR",
                "primal": None,
                "dual": None,
                "nodes": None,
                "wall_time_s": elapsed,
                "error": f"exit={proc.returncode} stderr={proc.stderr.strip()}",
            },
            None,
        )
    data = json.loads(json_path.read_text())
    return (
        {
            "status": data.get("status", "UNKNOWN"),
            "primal": data.get("primal_bound"),
            "dual": data.get("dual_bound"),
            "nodes": data.get("nodes"),
            "wall_time_s": float(data.get("wall_time_s", elapsed)),
            "error": None,
        },
        sol_path if sol_path.exists() else None,
    )


def run_highs(mps: Path, time_limit: float, seed: int, workdir: Path) -> tuple[dict, Path | None]:
    raw_sol = workdir / "highs_raw.sol"
    miplib_sol = workdir / "highs.sol"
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
        "--solution_file",
        str(raw_sol),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr

    status = "UNKNOWN"
    primal: float | None = None
    dual: float | None = None
    nodes: int | None = None
    has_feasible = False

    if raw_sol.exists():
        lines = raw_sol.read_text().splitlines()
        for idx, line in enumerate(lines):
            if line.strip() == "Model status" and idx + 1 < len(lines):
                ms = lines[idx + 1].strip().lower()
                if ms == "optimal":
                    status = "OPTIMAL"
                elif ms == "infeasible":
                    status = "INFEASIBLE"
                elif "unbounded" in ms:
                    status = "UNBOUNDED"
                elif "time limit" in ms:
                    status = "TIME_LIMIT"
            elif line.strip() == "Feasible":
                has_feasible = True
            elif line.startswith("Objective "):
                val = float(line.split()[1])
                if math.isfinite(val):
                    primal = val
            elif line.startswith("Objective_bound "):
                val = float(line.split()[1])
                if math.isfinite(val):
                    dual = val

        if has_feasible:
            vals: dict[str, float] = {}
            in_cols = False
            for line in lines:
                if line.startswith("# Columns"):
                    in_cols = True
                    continue
                if line.startswith("# Rows") or line.startswith("# Dual"):
                    in_cols = False
                    continue
                if in_cols and line.strip():
                    parts = line.split()
                    if len(parts) >= 2:
                        vals[parts[0]] = float(parts[1])
            write_miplib_sol(miplib_sol, primal, vals)

    m_nodes = re.search(r"Nodes\s+(\d+)", out)
    if m_nodes:
        nodes = int(m_nodes.group(1))
    if status == "UNKNOWN":
        if "Model status      : Optimal" in out:
            status = "OPTIMAL"
        elif "Model status      : Infeasible" in out:
            status = "INFEASIBLE"
        elif "Time limit reached" in out or "Parser reached timeout" in out:
            status = "TIME_LIMIT"

    if not has_feasible:
        primal = None

    err = None
    if proc.returncode not in (0, 1) and status != "TIME_LIMIT":
        err = f"highs exit={proc.returncode}"

    return (
        {
            "status": status,
            "primal": primal,
            "dual": dual,
            "nodes": nodes,
            "wall_time_s": elapsed,
            "error": err,
        },
        miplib_sol if miplib_sol.exists() else None,
    )


def run_scip(mps: Path, time_limit: float, seed: int, workdir: Path) -> tuple[dict, Path | None]:
    raw_sol = workdir / "scip_raw.sol"
    miplib_sol = workdir / "scip.sol"
    cmd = [
        "scip",
        "-r",
        str(seed),
        "-c",
        f"set limits time {time_limit}",
        "-c",
        "set parallel maxnthreads 1",
        "-c",
        f"read {mps}",
        "-c",
        "optimize",
        "-c",
        f"write solution {raw_sol}",
        "-c",
        "quit",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr

    status = "UNKNOWN"
    m_stat = re.search(r"SCIP Status\s*:\s*(.+)", out)
    if m_stat:
        st = m_stat.group(1).lower()
        if "optimal solution found" in st:
            status = "OPTIMAL"
        elif "infeasible" in st:
            status = "INFEASIBLE"
        elif "unbounded" in st:
            status = "UNBOUNDED"
        elif "time limit" in st:
            status = "TIME_LIMIT"

    primal: float | None = None
    dual: float | None = None
    nodes: int | None = None
    m_p = re.search(r"Primal Bound\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
    if m_p:
        val = float(m_p.group(1))
        if abs(val) < 1e19:
            primal = val
    m_d = re.search(r"Dual Bound\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
    if m_d:
        val = float(m_d.group(1))
        if abs(val) < 1e19:
            dual = val
    m_n = re.search(r"Solving Nodes\s*:\s*(\d+)", out)
    if m_n:
        nodes = int(m_n.group(1))

    if raw_sol.exists() and primal is not None:
        vals: dict[str, float] = {}
        sol_obj = primal
        for line in raw_sol.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("solution status:") or s.startswith("no solution"):
                continue
            if s.startswith("objective value:"):
                sol_obj = float(s.split(":", 1)[1].strip())
                continue
            parts = s.split()
            if len(parts) >= 2:
                vals[parts[0]] = float(parts[1])
        write_miplib_sol(miplib_sol, sol_obj, vals)

    return (
        {
            "status": status,
            "primal": primal,
            "dual": dual,
            "nodes": nodes,
            "wall_time_s": elapsed,
            "error": None if proc.returncode == 0 else f"scip exit={proc.returncode}",
        },
        miplib_sol if miplib_sol.exists() else None,
    )


def run_cbc(mps: Path, time_limit: float, seed: int, workdir: Path) -> tuple[dict, Path | None]:
    raw_sol = workdir / "cbc_raw.sol"
    miplib_sol = workdir / "cbc.sol"
    input_mps = mps
    if mps.suffix == ".gz":
        # Decompress to temp file so CBC works identically across platforms regardless of zlib build.
        input_mps = workdir / mps.stem
        with gzip.open(mps, "rb") as src, input_mps.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    cmd = [
        "cbc",
        str(input_mps),
        "-sec",
        str(time_limit),
        "-threads",
        "1",
        "-randomCbcSeed",
        str(seed),
        "-solve",
        "-solu",
        str(raw_sol),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr

    status = "UNKNOWN"
    if "Result - Optimal solution found" in out:
        status = "OPTIMAL"
    elif (
        "Result - Problem proven infeasible" in out
        or "Result - Linear relaxation infeasible" in out
        or "Problem is infeasible" in out
    ):
        status = "INFEASIBLE"
    elif "Result - Problem is unbounded" in out or "Problem is unbounded" in out:
        status = "UNBOUNDED"
    elif "Result - Stopped on time limit" in out or "Stopped on time" in out:
        status = "TIME_LIMIT"

    primal: float | None = None
    dual: float | None = None
    nodes: int | None = None
    m_obj = re.search(r"Objective value:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
    if m_obj:
        primal = float(m_obj.group(1))
    m_lb = re.search(r"Lower bound:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
    if m_lb:
        dual = float(m_lb.group(1))
    if status == "OPTIMAL" and primal is not None and dual is None:
        dual = primal
    m_n = re.search(r"Enumerated nodes:\s*(\d+)", out)
    if m_n:
        nodes = int(m_n.group(1))

    if raw_sol.exists() and status != "INFEASIBLE":
        lines = raw_sol.read_text().splitlines()
        if lines and not lines[0].lower().startswith("infeasible") and "no feasible" not in lines[0].lower():
            vals: dict[str, float] = {}
            for line in lines[1:]:
                parts = line.split()
                if len(parts) >= 3 and parts[0].lstrip("-").isdigit():
                    vals[parts[1]] = float(parts[2])
            if primal is not None:
                write_miplib_sol(miplib_sol, primal, vals)

    return (
        {
            "status": status,
            "primal": primal,
            "dual": dual,
            "nodes": nodes,
            "wall_time_s": elapsed,
            "error": None if proc.returncode == 0 else f"cbc exit={proc.returncode}",
        },
        miplib_sol if miplib_sol.exists() else None,
    )


SOLVER_ADAPTERS = {
    "solver": run_rust_solver,
    "highs": run_highs,
    "scip": run_scip,
    "cbc": run_cbc,
}


def verify_solution_files(mps: Path, sol_path: Path) -> tuple[bool, bool | None, list[str]]:
    errors: list[str] = []
    # 1. Internal independent Rust verifier (`solver check`)
    check_ok = True
    if RUST_SOLVER_BIN.exists():
        proc = subprocess.run(
            [str(RUST_SOLVER_BIN), "check", str(mps), str(sol_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            check_ok = False
            errors.append(f"solver check failed: {(proc.stdout + proc.stderr).strip()}")

    # 2. Official MIPLIB 2017 C++ solchecker (exact GMP rational arithmetic)
    solchecker_ok: bool | None = None
    if SOLCHECKER_BIN.exists():
        proc = subprocess.run(
            [str(SOLCHECKER_BIN), str(mps), str(sol_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        out = proc.stdout + "\n" + proc.stderr
        read_mps = re.search(r"Read MPS:\s*(\d+)", out)
        read_sol = re.search(r"Read SOL:\s*(\d+)", out)
        check_sol = re.search(
            r"Check SOL:\s*Integrality\s+(\d+)\s+Constraints\s+(\d+)\s+Objective\s+(\d+)",
            out,
        )
        solchecker_ok = (
            proc.returncode == 0
            and read_mps is not None
            and read_mps.group(1) == "1"
            and read_sol is not None
            and read_sol.group(1) == "1"
            and check_sol is not None
            and all(check_sol.group(i) == "1" for i in (1, 2, 3))
        )
        if not solchecker_ok:
            errors.append(f"MIPLIB solchecker failed: {out.strip()[:300]}")

    return check_ok, solchecker_ok, errors


def check_solu_consistency(
    status: str, primal: float | None, dual: float | None, entry: SoluEntry | None
) -> tuple[bool, list[str]]:
    if entry is None or entry.kind in ("unkn", "unbd"):
        return True, []
    errors: list[str] = []
    if entry.kind == "opt" and entry.value is not None:
        opt = entry.value
        tol = max(OBJ_ABS_TOL, OBJ_REL_TOL * max(1.0, abs(opt)))
        if status == "INFEASIBLE":
            errors.append(f"claimed INFEASIBLE on known OPTIMAL ({opt})")
        if dual is not None and dual > opt + tol:
            errors.append(f"invalid dual bound {dual} > known opt {opt}")
        if primal is not None and primal < opt - tol:
            errors.append(f"impossible primal {primal} < known opt {opt}")
    elif entry.kind == "best" and entry.value is not None:
        bks = entry.value
        tol = max(OBJ_ABS_TOL, OBJ_REL_TOL * max(1.0, abs(bks)))
        if status == "INFEASIBLE":
            errors.append(f"claimed INFEASIBLE on known feasible BKS ({bks})")
        if dual is not None and dual > bks + tol:
            errors.append(f"invalid dual bound {dual} > known BKS {bks}")
    elif entry.kind == "inf":
        if primal is not None or status == "OPTIMAL":
            errors.append("claimed feasible/optimal on known INFEASIBLE instance")
    return len(errors) == 0, errors


def eval_one(
    mps: Path,
    solver_name: str,
    time_limit: float,
    seed: int,
    solu_map: dict[str, SoluEntry],
    check_repeatability: bool,
) -> RunResult:
    inst = instance_name(mps)
    adapter = SOLVER_ADAPTERS[solver_name]
    with tempfile.TemporaryDirectory(prefix=f"bench_{solver_name}_") as td:
        workdir = Path(td)
        res, sol_path = adapter(mps, time_limit, seed, workdir)
        errors: list[str] = []
        if res.get("error"):
            errors.append(str(res["error"]))

        check_ok = True
        solchecker_ok: bool | None = None
        if sol_path is not None and sol_path.exists():
            check_ok, solchecker_ok, v_errs = verify_solution_files(mps, sol_path)
            errors.extend(v_errs)

        solu_ok, s_errs = check_solu_consistency(
            res["status"], res["primal"], res["dual"], solu_map.get(inst)
        )
        errors.extend(s_errs)

        if check_repeatability and solver_name == "solver":
            rep_dir = workdir / "rep"
            rep_dir.mkdir(exist_ok=True)
            res2, _ = adapter(mps, time_limit, seed, rep_dir)
            if (
                res2["status"] != res["status"]
                or res2["primal"] != res["primal"]
                or res2["dual"] != res["dual"]
                or res2["nodes"] != res["nodes"]
            ):
                errors.append(f"non-deterministic solver run: {res} vs {res2}")
                check_ok = False

        gap_pct: float | None = None
        if res["primal"] is not None and res["dual"] is not None:
            denom = max(abs(res["primal"]), abs(res["dual"]), 1e-10)
            gap_pct = abs(res["primal"] - res["dual"]) / denom * 100.0
        elif res["status"] in ("OPTIMAL", "INFEASIBLE"):
            gap_pct = 0.0

        return RunResult(
            instance=inst,
            solver=solver_name,
            status=res["status"],
            primal=res["primal"],
            dual=res["dual"],
            gap_pct=gap_pct,
            nodes=res["nodes"],
            wall_time_s=float(res["wall_time_s"]),
            check_ok=check_ok,
            solchecker_ok=solchecker_ok,
            solu_ok=solu_ok,
            errors=errors,
        )


def shifted_geom_mean(values: list[float], shift: float = 10.0) -> float:
    if not values:
        return 0.0
    mean_log = sum(math.log(max(0.0, v) + shift) for v in values) / len(values)
    return math.exp(mean_log) - shift


def solver_version(name: str) -> str:
    try:
        if name == "solver":
            p = subprocess.run([str(RUST_SOLVER_BIN), "--version"], capture_output=True, text=True, timeout=5, check=False)
            return (p.stdout or p.stderr).strip()
        if name == "highs":
            p = subprocess.run(["highs", "--version"], capture_output=True, text=True, timeout=5, check=False)
            m = re.search(r"HiGHS version\s+([\d.]+)", p.stdout + p.stderr)
            return f"HiGHS {m.group(1)}" if m else "HiGHS"
        if name == "scip":
            p = subprocess.run(["scip", "--version"], capture_output=True, text=True, timeout=5, check=False)
            m = re.search(r"SCIP version\s+([\d.]+)", p.stdout + p.stderr)
            return f"SCIP {m.group(1)}" if m else "SCIP"
        if name == "cbc":
            p = subprocess.run(["cbc"], input="quit\n", capture_output=True, text=True, timeout=3, check=False)
            m = re.search(r"Version:\s*([\d.]+)", p.stdout + p.stderr)
            return f"CBC {m.group(1)}" if m else "CBC"
    except Exception:
        pass
    return name


def run_benchmark(
    tier: int,
    solvers: list[str],
    time_limit: float,
    jobs: int,
    seed: int,
    check_repeatability: bool,
) -> int:
    solu_map = parse_solu(SOLU_FILE)

    if tier == 0:
        fixtures = sorted(FIXTURE_DIR.glob("*.mps"))
        regressions = sorted(REGRESSION_DIR.glob("*.mps")) if REGRESSION_DIR.exists() else []
        fuzz_dir = BENCH_DIR / "cache" / "tier0_fuzz"
        fuzzed = generate_tier0_random_milps(fuzz_dir, count=16, seed=2026)
        instances = fixtures + regressions + fuzzed
    else:
        instances = fetch_tier(tier, jobs=max(2, jobs))

    print(
        f"Running Tier {tier} ({len(instances)} instances) | solvers={','.join(solvers)} | "
        f"limit={time_limit}s | jobs={jobs} | solchecker={'ON' if SOLCHECKER_BIN.exists() else 'OFF'}"
    )

    all_results: list[RunResult] = []
    # Run solver-by-solver so Tier 0 can optionally derive reference .solu from HiGHS for synthetic fixtures.
    ordered_solvers = (["highs"] + [s for s in solvers if s != "highs"]) if "highs" in solvers else solvers
    tier0_ref: dict[str, SoluEntry] = dict(solu_map)

    for sname in ordered_solvers:
        if sname != "solver" and shutil.which(sname) is None:
            print(f"SKIP {sname}: binary not found on PATH")
            continue
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [
                pool.submit(
                    eval_one,
                    mps,
                    sname,
                    time_limit,
                    seed,
                    tier0_ref,
                    check_repeatability,
                )
                for mps in instances
            ]
            s_results = [f.result() for f in futs]
        all_results.extend(s_results)

        # On Tier 0 synthetic problems, populate ground-truth oracle from verified HiGHS optimal/infeasible runs.
        if tier == 0 and sname == "highs":
            for r in s_results:
                if r.instance not in tier0_ref and r.check_ok and (r.solchecker_ok in (None, True)):
                    if r.status == "OPTIMAL" and r.primal is not None:
                        tier0_ref[r.instance] = SoluEntry("opt", r.primal)
                    elif r.status == "INFEASIBLE":
                        tier0_ref[r.instance] = SoluEntry("inf", None)

    # Save structured outputs
    out_dir = BENCH_DIR / "results" / "latest"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_out = out_dir / f"tier{tier}_{ts}.json"
    csv_out = out_dir / f"tier{tier}_{ts}.csv"

    json_out.write_text(json.dumps([asdict(r) for r in all_results], indent=2))
    with csv_out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "instance",
                "solver",
                "status",
                "primal",
                "dual",
                "gap_pct",
                "nodes",
                "wall_time_s",
                "check_ok",
                "solchecker_ok",
                "solu_ok",
                "errors",
            ],
        )
        writer.writeheader()
        for r in all_results:
            row = asdict(r)
            row["errors"] = "; ".join(r.errors)
            writer.writerow(row)

    # Print Mittelmann summary table
    print("\n| Solver | Version | Run | Solved | Failures | SGM Time (10s) | Mean Unsolved Gap |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    total_failures = 0
    for sname in solvers:
        rows = [r for r in all_results if r.solver == sname]
        if not rows:
            continue
        solved = sum(1 for r in rows if r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED"))
        failures = sum(
            1
            for r in rows
            if (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or bool(r.errors)
        )
        total_failures += failures
        times = [
            min(r.wall_time_s, time_limit) if r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") else time_limit
            for r in rows
        ]
        sgm = shifted_geom_mean(times, shift=10.0)
        unsolved_gaps = [r.gap_pct for r in rows if r.status not in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") and r.gap_pct is not None]
        gap_str = f"{sum(unsolved_gaps)/len(unsolved_gaps):.2f}%" if unsolved_gaps else "—"
        print(
            f"| {sname} | {solver_version(sname)} | {len(rows)} | {solved}/{len(rows)} | {failures} | {sgm:.3f}s | {gap_str} |"
        )

    if total_failures > 0:
        print("\nFAILURES DETECTED:")
        for r in all_results:
            if (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or r.errors:
                print(f"  - [{r.solver}] {r.instance}: {'; '.join(r.errors)}")
        return 1

    print(f"\nSaved detailed results -> {csv_out.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MIPLIB 2017 benchmark & verification harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build-solchecker", help="Download and compile official MIPLIB 2017 solchecker")

    p_fetch = sub.add_parser("fetch", help="Download and cache instances for a tier")
    p_fetch.add_argument("--tier", type=int, choices=[1, 2, 3], required=True)
    p_fetch.add_argument("--jobs", type=int, default=4)

    p_run = sub.add_parser("run", help="Run solvers and verify every answer")
    p_run.add_argument("--tier", type=int, choices=[0, 1, 2, 3], required=True)
    p_run.add_argument("--solvers", type=str, default="solver,cbc,scip,highs")
    p_run.add_argument("--time-limit", type=float, default=15.0)
    p_run.add_argument("--jobs", type=int, default=2)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--check-repeatability", action="store_true")

    args = parser.parse_args()
    if args.cmd == "build-solchecker":
        build_solchecker()
        return 0
    if args.cmd == "fetch":
        paths = fetch_tier(args.tier, jobs=args.jobs)
        print(f"Tier {args.tier} ready: {len(paths)} cached instances in {CACHE_DIR}")
        return 0
    if args.cmd == "run":
        solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
        return run_benchmark(
            tier=args.tier,
            solvers=solvers,
            time_limit=args.time_limit,
            jobs=args.jobs,
            seed=args.seed,
            check_repeatability=args.check_repeatability,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
