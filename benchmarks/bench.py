#!/usr/bin/env python3
"""MIPLIB 2017 benchmark, verification, and baseline runner for `edt-solver`.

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
import functools
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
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
SOLCHECKER_BIN = (
    Path(os.environ["SOLCHECKER_BIN"])
    if os.environ.get("SOLCHECKER_BIN")
    else TOOLS_DIR / "bin" / "solchecker"
)
SOLU_FILE = MANIFEST_DIR / "miplib2017-v38.solu"
TIER0_SOLU_FILE = FIXTURE_DIR / "tier0.solu"
RUST_SOLVER_NAME = "edt-solver"
LEGACY_RUST_SOLVER_NAMES = frozenset({"edt-solver", "solver"})


def is_rust_solver_name(name: str) -> bool:
    return name in LEGACY_RUST_SOLVER_NAMES


RUST_SOLVER_BIN = (
    Path(os.environ["SOLVER_BIN"])
    if os.environ.get("SOLVER_BIN")
    else ROOT / "target" / "release" / "edt-solver"
)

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
    internal_time_s: float | None = None
    lp_iters: int | None = None
    cuts_applied: int | None = None
    parse_s: float | None = None
    presolve_s: float | None = None
    root_lp_s: float | None = None
    cuts_s: float | None = None
    heuristics_s: float | None = None
    search_s: float | None = None
    primal_dual_integral: float | None = None
    root_lp_bound: float | None = None
    orig_rows: int | None = None
    orig_cols: int | None = None
    orig_nnz: int | None = None
    presolved_rows: int | None = None
    presolved_cols: int | None = None
    presolved_nnz: int | None = None
    root_bound_after_cuts: float | None = None
    time_to_first_feasible_s: float | None = None
    lp_refactorizations: int | None = None
    strong_branch_time_s: float | None = None
    work_units: int | None = None
    cpu_time_s: float | None = None
    peak_rss_mb: float | None = None
    exit_code: int | None = None
    signal_name: str | None = None
    cpu_starved: bool = False
    sense: str | None = None
    raw_json_path: str | None = None
    raw_trace_path: str | None = None


CSV_FIELDNAMES: list[str] = [
    "instance",
    "solver",
    "status",
    "primal",
    "dual",
    "gap_pct",
    "nodes",
    "wall_time_s",
    "internal_time_s",
    "lp_iters",
    "cuts_applied",
    "parse_s",
    "presolve_s",
    "root_lp_s",
    "cuts_s",
    "heuristics_s",
    "search_s",
    "primal_dual_integral",
    "check_ok",
    "solchecker_ok",
    "solu_ok",
    "errors",
    "root_lp_bound",
    "orig_rows",
    "orig_cols",
    "orig_nnz",
    "presolved_rows",
    "presolved_cols",
    "presolved_nnz",
    "root_bound_after_cuts",
    "time_to_first_feasible_s",
    "lp_refactorizations",
    "strong_branch_time_s",
    "work_units",
    "cpu_time_s",
    "peak_rss_mb",
    "exit_code",
    "signal_name",
    "cpu_starved",
    "sense",
    "raw_json_path",
    "raw_trace_path",
]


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


DEFAULT_TIER0_FUZZ_COUNT = 16
DEFAULT_TIER0_FUZZ_SEED = 2026


def resolve_tier0_fuzz_seed(raw: int | str | None) -> int:
    if raw is None:
        return DEFAULT_TIER0_FUZZ_SEED
    if isinstance(raw, bool):
        raise ValueError(f"invalid --fuzz-seed value: {raw!r}")
    if isinstance(raw, int):
        return raw
    text = str(raw).strip().lower()
    if text == "random":
        return secrets.randbelow(2**31 - 1) + 1
    return int(text)


def tier0_fuzz_dir(base_dir: Path, count: int, seed: int) -> Path:
    if seed == DEFAULT_TIER0_FUZZ_SEED and count == DEFAULT_TIER0_FUZZ_COUNT:
        return base_dir
    return base_dir / f"seed_{seed}_n{count}"


def generate_tier0_random_milps(
    out_dir: Path,
    count: int = DEFAULT_TIER0_FUZZ_COUNT,
    seed: int = DEFAULT_TIER0_FUZZ_SEED,
) -> list[Path]:
    """Generates repeatable small MILPs exercising MPS sections and bound types for Tier 0 fuzzing."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for idx in range(count):
        name = f"fuzz_milp_{idx:02d}"
        n_vars = rng.randint(6, 12)
        n_rows = rng.randint(4, 8)
        n_int = rng.randint(n_vars // 2, max(1, n_vars - 1))
        ensure_feas = idx % 5 != 4
        is_max = idx % 3 == 1
        nameless_bounds = idx % 4 == 2

        var_names = [f"x{j}" if j < n_int else f"y{j}" for j in range(n_vars)]
        bound_specs: list[tuple[str, float | None, float | None]] = []
        anchor: list[float] = []
        unbounded_vars: list[int] = []

        for j in range(n_vars):
            if j < n_int:
                mode = (idx + j) % 4
                if mode == 0:
                    bound_specs.append(("BV", None, None))
                    anchor.append(float(rng.randint(0, 1)))
                elif mode == 1:
                    bound_specs.append(("UI", None, 3.0))
                    anchor.append(float(rng.randint(0, 3)))
                elif mode == 2:
                    lo = float(rng.randint(-3, -1))
                    up = float(rng.randint(1, 3))
                    bound_specs.append(("LO_UI", lo, up))
                    anchor.append(float(rng.randint(int(lo), int(up))))
                else:
                    up = float(rng.randint(-2, -1))
                    bound_specs.append(("MI_UI_NEG", None, up))
                    anchor.append(float(rng.randint(-4, int(up))))
                    unbounded_vars.append(j)
            else:
                mode = (idx + j) % 5
                if mode == 0:
                    bound_specs.append(("UP", None, 5.0))
                    anchor.append(round(rng.uniform(0.0, 4.0), 1))
                elif mode == 1:
                    lo = round(rng.uniform(-4.0, -2.0), 1)
                    up = round(rng.uniform(-1.5, -0.5), 1)
                    bound_specs.append(("LO_UP_NEG", lo, up))
                    anchor.append(round(rng.uniform(lo, up), 1))
                elif mode == 2:
                    bound_specs.append(("MI_OPEN", None, None))
                    anchor.append(round(rng.uniform(-2.0, 3.0), 1))
                    unbounded_vars.append(j)
                elif mode == 3:
                    up = round(rng.uniform(-2.0, -0.5), 1)
                    bound_specs.append(("MI_UP_NEG", None, up))
                    anchor.append(round(rng.uniform(-4.0, up), 1))
                    unbounded_vars.append(j)
                else:
                    bound_specs.append(("FR", None, None))
                    anchor.append(round(rng.uniform(-3.0, 3.0), 1))
                    unbounded_vars.append(j)

        lines = [f"NAME          {name}"]
        if is_max:
            lines.extend(["OBJSENSE", " MAX"])
        lines.extend(["ROWS", " N  obj"])
        senses: list[str] = []
        for i in range(n_rows):
            if i == 0 and idx % 2 == 0:
                senses.append("E")
            elif i == 1 and idx % 4 == 1:
                senses.append("E")
            else:
                senses.append(rng.choice(["L", "G"]))
        for i, s in enumerate(senses):
            lines.append(f" {s}  r{i}")
        for j in unbounded_vars:
            lines.append(f" L  b{j}")

        lines.append("COLUMNS")
        mat = [[0.0] * n_vars for _ in range(n_rows)]
        obj = [round(rng.uniform(-10.0, 10.0), 1) for _ in range(n_vars)]
        for i in range(n_rows):
            for j in range(n_vars):
                if rng.random() < 0.65:
                    mat[i][j] = round(rng.uniform(-5.0, 8.0), 1)

        unbounded_set = set(unbounded_vars)
        lines.append("    MARK0000  'MARKER'                 'INTORG'")
        for j in range(n_int):
            vname = var_names[j]
            lines.append(f"    {vname:<10s}obj       {obj[j]:.2f}")
            for i in range(n_rows):
                if mat[i][j] != 0.0:
                    lines.append(f"    {vname:<10s}{f'r{i}':<10s}{mat[i][j]:.2f}")
            if j in unbounded_set:
                lines.append(f"    {vname:<10s}{f'b{j}':<10s}1.00")
        lines.append("    MARK0001  'MARKER'                 'INTEND'")
        for j in range(n_int, n_vars):
            vname = var_names[j]
            lines.append(f"    {vname:<10s}obj       {obj[j]:.2f}")
            for i in range(n_rows):
                if mat[i][j] != 0.0:
                    lines.append(f"    {vname:<10s}{f'r{i}':<10s}{mat[i][j]:.2f}")
            if j in unbounded_set:
                lines.append(f"    {vname:<10s}{f'b{j}':<10s}1.00")

        lines.append("RHS")
        margins: list[float] = []
        for i, s in enumerate(senses):
            act = round(sum(mat[i][j] * anchor[j] for j in range(n_vars)), 2)
            if ensure_feas:
                if s == "E":
                    margin = 0.0
                    rhs = act
                else:
                    margin = round(rng.uniform(0.0, 4.0), 1)
                    rhs = round(act + margin, 2) if s == "L" else round(act - margin, 2)
            else:
                margin = 0.0
                rhs = round(rng.uniform(-5.0, 5.0), 1)
            margins.append(margin)
            lines.append(f"    rhs1      {f'r{i}':<10s}{rhs:.2f}")
        for j in unbounded_vars:
            b_rhs = round(anchor[j] + 4.0, 2) if ensure_feas else 5.0
            lines.append(f"    rhs1      {f'b{j}':<10s}{b_rhs:.2f}")

        range_entries: list[tuple[str, float]] = []
        for i, s in enumerate(senses):
            if i == 0 and s == "E":
                continue
            if rng.random() < 0.35:
                extra = round(rng.uniform(0.5, 4.0), 1)
                sign = rng.choice([-1.0, 1.0])
                rval = round(sign * (margins[i] + extra), 2)
                range_entries.append((f"r{i}", rval))
        for j in unbounded_vars:
            range_entries.append((f"b{j}", 8.0 if ensure_feas else 10.0))
        if range_entries:
            lines.append("RANGES")
            for rname, rval in range_entries:
                lines.append(f"    rng1      {rname:<10s}{rval:.2f}")

        lines.append("BOUNDS")

        def _fmt_bnd(btype: str, vname: str, val: float | None = None) -> str:
            if nameless_bounds:
                return f" {btype} {vname}" if val is None else f" {btype} {vname:<10s}{val:.2f}"
            if val is None:
                return f" {btype} bnd1      {vname}"
            return f" {btype} bnd1      {vname:<10s}{val:.2f}"

        for j, (kind, lo, up) in enumerate(bound_specs):
            vname = var_names[j]
            if kind == "BV":
                lines.append(_fmt_bnd("BV", vname))
            elif kind == "UI":
                lines.append(_fmt_bnd("UI", vname, up))
            elif kind == "LO_UI":
                lines.append(_fmt_bnd("LO", vname, lo))
                lines.append(_fmt_bnd("UI", vname, up))
            elif kind == "MI_UI_NEG":
                lines.append(_fmt_bnd("MI", vname))
                lines.append(_fmt_bnd("UI", vname, up))
            elif kind == "UP":
                lines.append(_fmt_bnd("UP", vname, up))
            elif kind == "LO_UP_NEG":
                lines.append(_fmt_bnd("LO", vname, lo))
                lines.append(_fmt_bnd("UP", vname, up))
            elif kind == "MI_OPEN":
                lines.append(_fmt_bnd("MI", vname))
            elif kind == "MI_UP_NEG":
                lines.append(_fmt_bnd("MI", vname))
                lines.append(_fmt_bnd("UP", vname, up))
            elif kind == "FR":
                lines.append(_fmt_bnd("FR", vname))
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


@dataclass
class MeasuredProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    wall_time_s: float
    cpu_time_s: float | None
    peak_rss_mb: float | None
    timed_out: bool
    signal_name: str | None


def decode_signal_name(returncode: int | None) -> str | None:
    if returncode is None or returncode >= 0:
        return None
    signum = -returncode
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"SIG{signum}"


def is_cpu_starved(wall_time_s: float, cpu_time_s: float | None, threads: int = 1) -> bool:
    return (
        threads == 1
        and wall_time_s >= 1.0
        and cpu_time_s is not None
        and math.isfinite(cpu_time_s)
        and cpu_time_s < 0.70 * wall_time_s
    )


def _ru_maxrss_to_mb(ru_maxrss: int | float) -> float | None:
    if ru_maxrss <= 0:
        return None
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def run_subprocess_measured(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout_s: float,
    grace_s: float = 2.0,
    env: dict[str, str] | None = None,
) -> MeasuredProcessResult:
    """Runs a subprocess with `os.wait4` resource accounting and SIGTERM -> SIGKILL watchdog."""
    t0 = time.perf_counter()
    with tempfile.TemporaryFile() as stdout_f, tempfile.TemporaryFile() as stderr_f:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=stdout_f,
            stderr=stderr_f,
            env=env,
        )
        lock = threading.Lock()
        done = False
        timed_out = False
        kill_timer: threading.Timer | None = None

        def _on_kill() -> None:
            with lock:
                if done:
                    return
                try:
                    proc.kill()
                except OSError:
                    pass

        def _on_term() -> None:
            nonlocal timed_out, kill_timer
            with lock:
                if done:
                    return
                timed_out = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                kill_timer = threading.Timer(max(0.05, float(grace_s)), _on_kill)
                kill_timer.daemon = True
                kill_timer.start()

        term_timer = threading.Timer(max(0.001, float(timeout_s)), _on_term)
        term_timer.daemon = True
        term_timer.start()

        rusage = None
        rc: int | None = None
        try:
            while True:
                try:
                    _, wait_status, rusage = os.wait4(proc.pid, 0)
                    break
                except InterruptedError:
                    continue
            rc = os.waitstatus_to_exitcode(wait_status)
            proc.returncode = rc
        finally:
            with lock:
                done = True
                was_timed_out = timed_out
                kt = kill_timer
            term_timer.cancel()
            if kt is not None:
                kt.cancel()
            if proc.returncode is None:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass

        elapsed = time.perf_counter() - t0
        stdout_f.seek(0)
        stderr_f.seek(0)
        stdout_text = stdout_f.read().decode("utf-8", errors="replace")
        stderr_text = stderr_f.read().decode("utf-8", errors="replace")

    cpu_time_s: float | None = None
    peak_rss_mb: float | None = None
    if rusage is not None:
        cpu_time_s = float(rusage.ru_utime) + float(rusage.ru_stime)
        peak_rss_mb = _ru_maxrss_to_mb(rusage.ru_maxrss)

    return MeasuredProcessResult(
        returncode=rc,
        stdout=stdout_text,
        stderr=stderr_text,
        wall_time_s=elapsed,
        cpu_time_s=cpu_time_s,
        peak_rss_mb=peak_rss_mb,
        timed_out=was_timed_out,
        signal_name=decode_signal_name(rc),
    )


def _berthold_normalized_gap(primal: float | None, dual: float | None) -> float:
    if primal is None or dual is None:
        return 1.0
    if not (math.isfinite(primal) and math.isfinite(dual)):
        return 1.0
    denom = max(abs(primal), abs(dual))
    if denom <= 1e-10:
        return 0.0 if abs(primal - dual) <= 1e-10 else 1.0
    return min(1.0, max(0.0, abs(primal - dual) / denom))


def recover_from_trace_jsonl(
    trace_path: Path,
    *,
    end_time_s: float | None = None,
) -> dict | None:
    """Recovers last known bounds, work counters, and partial Berthold PDI from streamed trace JSONL."""
    if not trace_path.exists():
        return None
    try:
        raw_lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    cur_t = 0.0
    cur_p: float | None = None
    cur_d: float | None = None
    integral = 0.0
    nodes: int | None = None
    lp_iters: int | None = None
    work_units: int | None = None
    status: str | None = None
    events_parsed = 0

    def _fin(val: object) -> float | None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            if math.isfinite(fv):
                return fv
        return None

    def _iint(val: object) -> int | None:
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        return None

    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        events_parsed += 1
        ev = str(obj.get("event") or "").strip().lower().replace("_", "")
        t = _fin(obj.get("elapsed_s"))

        n_val = _iint(obj.get("nodes"))
        if n_val is not None:
            nodes = n_val
        li_val = _iint(obj.get("lp_iters"))
        if li_val is not None:
            lp_iters = li_val
        wu_val = _iint(obj.get("work_units"))
        if wu_val is not None:
            work_units = wu_val

        if ev == "start":
            continue
        if ev in ("rootbound", "dualbound"):
            if t is not None:
                dt = max(0.0, t - cur_t)
                integral += _berthold_normalized_gap(cur_p, cur_d) * dt
                cur_t = max(cur_t, t)
            d = _fin(obj.get("dual_bound"))
            if d is not None:
                cur_d = d
        elif ev == "incumbent":
            if t is not None:
                dt = max(0.0, t - cur_t)
                integral += _berthold_normalized_gap(cur_p, cur_d) * dt
                cur_t = max(cur_t, t)
            p = _fin(obj.get("primal_bound"))
            if p is not None:
                cur_p = p
        elif ev == "heartbeat":
            if t is not None:
                dt = max(0.0, t - cur_t)
                integral += _berthold_normalized_gap(cur_p, cur_d) * dt
                cur_t = max(cur_t, t)
            p = _fin(obj.get("primal_bound"))
            if p is not None:
                cur_p = p
            d = _fin(obj.get("dual_bound"))
            if d is not None:
                cur_d = d
        elif ev == "finish":
            st = obj.get("status")
            if isinstance(st, str) and st:
                status = st
            if t is not None:
                dt = max(0.0, t - cur_t)
                gap = (
                    0.0
                    if (status == "INFEASIBLE" and cur_p is None and cur_d is None)
                    else _berthold_normalized_gap(cur_p, cur_d)
                )
                integral += gap * dt
                cur_t = max(cur_t, t)
            p = _fin(obj.get("primal_bound"))
            if p is not None:
                cur_p = p
            d = _fin(obj.get("dual_bound"))
            if d is not None:
                cur_d = d

    if events_parsed == 0:
        return None
    if end_time_s is not None and math.isfinite(end_time_s) and end_time_s > cur_t and status is None:
        integral += _berthold_normalized_gap(cur_p, cur_d) * (end_time_s - cur_t)
        cur_t = end_time_s

    return {
        "status": status,
        "primal_bound": cur_p,
        "dual_bound": cur_d,
        "nodes": nodes,
        "lp_iters": lp_iters,
        "work_units": work_units,
        "primal_dual_integral": integral,
        "elapsed_s": cur_t,
        "events_parsed": events_parsed,
    }


def normalize_obj_sense(raw: str | None) -> str:
    if not raw:
        return "min"
    tok = str(raw).strip().lower()
    if tok in ("max", "maximize", "maximise"):
        return "max"
    return "min"


def parse_mps_obj_sense(mps_path: Path) -> str:
    """Scans an `.mps` or `.mps.gz` header until `ROWS`/`COLUMNS` and returns `'min'` or `'max'`."""
    if not mps_path.exists():
        return "min"
    opener = gzip.open if mps_path.suffix == ".gz" else open
    in_objsense = False
    try:
        with opener(mps_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line or line[0] == "*":
                    continue
                stripped = line.strip()
                if not stripped:
                    continue
                if not line[0].isspace():
                    parts = stripped.split()
                    head = parts[0].upper()
                    if head in ("ROWS", "COLUMNS", "ENDATA"):
                        break
                    if head == "OBJSENSE":
                        if len(parts) >= 2:
                            return normalize_obj_sense(parts[1])
                        in_objsense = True
                    else:
                        in_objsense = False
                elif in_objsense:
                    return normalize_obj_sense(stripped.split()[0])
    except OSError:
        return "min"
    return "min"


_SOLVER_HELP_FLAGS_CACHE: dict[tuple[str, int, int], frozenset[str]] = {}
_SOLVER_HELP_LOCK = threading.Lock()


def solver_supports_flag(solver_bin: Path, flag: str) -> bool:
    """Checks and caches whether `<solver_bin> solve --help` advertises `flag`."""
    try:
        resolved = solver_bin.resolve()
        st = resolved.stat()
        cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    except OSError:
        return False
    with _SOLVER_HELP_LOCK:
        cached = _SOLVER_HELP_FLAGS_CACHE.get(cache_key)
    if cached is not None:
        return flag in cached
    flags: set[str] = set()
    try:
        proc = subprocess.run(
            [str(resolved), "solve", "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for m in re.finditer(r"(--[a-zA-Z0-9][a-zA-Z0-9-]*)", text):
            flags.add(m.group(1))
    except Exception:
        pass
    frozen = frozenset(flags)
    with _SOLVER_HELP_LOCK:
        _SOLVER_HELP_FLAGS_CACHE[cache_key] = frozen
    return flag in frozen


def artifact_stem(
    instance: str,
    *,
    order_id: int | None = None,
    seed_tag: int | None = None,
    repeat_idx: int | None = None,
) -> str:
    parts = [instance]
    if order_id is not None:
        parts.append(f"order{order_id}")
    if seed_tag is not None:
        parts.append(f"seed{seed_tag}")
    if repeat_idx is not None:
        parts.append(f"rep{repeat_idx}")
    return ".".join(parts)


def persist_raw_artifacts(
    artifacts_dir: Path | None,
    solver_name: str,
    stem: str,
    *,
    json_path: Path | None = None,
    trace_path: Path | None = None,
    sol_path: Path | None = None,
    keep_sol: bool = False,
) -> tuple[str | None, str | None]:
    if artifacts_dir is None:
        return None, None
    dest_dir = artifacts_dir / solver_name
    raw_json_str: str | None = None
    raw_trace_str: str | None = None
    if json_path is not None and json_path.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_json = dest_dir / f"{stem}.json"
        shutil.copy2(json_path, dest_json)
        raw_json_str = _display_path(dest_json)
    if trace_path is not None and trace_path.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_trace = dest_dir / f"{stem}.trace.jsonl"
        shutil.copy2(trace_path, dest_trace)
        raw_trace_str = _display_path(dest_trace)
    if keep_sol and sol_path is not None and sol_path.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sol_path, dest_dir / f"{stem}.sol")
    return raw_json_str, raw_trace_str


def parse_rust_solver_output(
    proc: MeasuredProcessResult,
    json_path: Path,
    trace_path: Path,
    *,
    watchdog_s: float,
    threads: int = 1,
    mps_sense: str = "min",
) -> dict:
    """Parses `edt-solver` outputs with strict exit-code/signal checks and trace JSONL fallback."""
    data: dict | None = None
    json_err: str | None = None
    if json_path.exists():
        try:
            raw_text = json_path.read_text(encoding="utf-8")
            if not raw_text.strip():
                json_err = "empty solver.json"
            else:
                parsed_obj = json.loads(raw_text)
                if isinstance(parsed_obj, dict):
                    data = parsed_obj
                else:
                    json_err = f"invalid solver.json root type: {type(parsed_obj).__name__}"
        except (OSError, json.JSONDecodeError) as exc:
            json_err = f"corrupt solver.json: {exc}"

    trace_rec = (
        recover_from_trace_jsonl(trace_path, end_time_s=proc.wall_time_s)
        if data is None
        else None
    )

    phases = (data.get("phases") or {}) if data else {}
    tel = (data.get("telemetry") or {}) if data else {}
    mat = tel.get("matrix") or {}
    lp_tel = tel.get("lp") or {}
    search_tel = tel.get("search") or {}

    def _opt(*pairs: tuple[dict, str]):
        for src, key in pairs:
            if isinstance(src, dict) and src.get(key) is not None:
                return src.get(key)
        return None

    sense = normalize_obj_sense((data.get("sense") if data else None) or mps_sense)
    cpu_starved = is_cpu_starved(proc.wall_time_s, proc.cpu_time_s, threads=threads)
    stderr_snip = proc.stderr.strip()[:300]
    normal_exit = proc.returncode in (0, 2, 3)

    if proc.timed_out:
        detail = (
            f" ({proc.signal_name})"
            if proc.signal_name
            else (f" (graceful {data.get('status')})" if data and data.get("status") else "")
        )
        error: str | None = f"process watchdog timeout after {watchdog_s:.1f}s{detail}"
        status = "TIMEOUT"
    elif proc.returncode is not None and proc.returncode < 0:
        sig_label = proc.signal_name or f"SIG{-proc.returncode}"
        parts = [f"killed by {sig_label} (exit={proc.returncode})"]
        if json_err:
            parts.append(json_err)
        if stderr_snip:
            parts.append(f"stderr={stderr_snip}")
        error = "; ".join(parts)
        status = "KILLED"
    elif not normal_exit:
        parts = [f"exit={proc.returncode}"]
        if json_err:
            parts.append(json_err)
        if stderr_snip:
            parts.append(f"stderr={stderr_snip}")
        error = " ".join(parts)
        status = "ERROR"
    elif data is None:
        parts = [json_err or "missing solver.json", f"exit={proc.returncode}"]
        if stderr_snip:
            parts.append(f"stderr={stderr_snip}")
        error = "; ".join(parts)
        status = "ERROR"
    else:
        status = str(data.get("status", "UNKNOWN"))
        error = None

    if data is not None:
        primal = data.get("primal_bound")
        dual = data.get("dual_bound")
        nodes = data.get("nodes")
        lp_iters = data.get("lp_iters")
        work_units = data.get("work_units")
        pdi = data.get("primal_dual_integral")
        internal_time_s = (
            float(data["wall_time_s"]) if data.get("wall_time_s") is not None else None
        )
        cuts_applied = data.get("cuts_applied")
    elif trace_rec is not None:
        primal = trace_rec["primal_bound"]
        dual = trace_rec["dual_bound"]
        nodes = trace_rec["nodes"]
        lp_iters = trace_rec["lp_iters"]
        work_units = trace_rec["work_units"]
        pdi = trace_rec["primal_dual_integral"]
        internal_time_s = trace_rec["elapsed_s"]
        cuts_applied = None
    else:
        primal = None
        dual = None
        nodes = None
        lp_iters = None
        work_units = None
        pdi = None
        internal_time_s = None
        cuts_applied = None

    return {
        "status": status,
        "primal": primal,
        "dual": dual,
        "nodes": nodes,
        "wall_time_s": proc.wall_time_s,
        "internal_time_s": internal_time_s,
        "lp_iters": lp_iters,
        "cuts_applied": cuts_applied,
        "parse_s": phases.get("parse_s"),
        "presolve_s": phases.get("presolve_s"),
        "root_lp_s": phases.get("root_lp_s"),
        "cuts_s": phases.get("cuts_s"),
        "heuristics_s": phases.get("heuristics_s"),
        "search_s": phases.get("search_s"),
        "primal_dual_integral": pdi,
        "root_lp_bound": _opt(
            (tel, "root_lp_bound"), (search_tel, "root_bound_before_cuts"), (data or {}, "root_lp_bound")
        ),
        "orig_rows": _opt((mat, "orig_rows"), (tel, "orig_rows"), (data or {}, "orig_rows")),
        "orig_cols": _opt((mat, "orig_cols"), (tel, "orig_cols"), (data or {}, "orig_cols")),
        "orig_nnz": _opt((mat, "orig_nnz"), (tel, "orig_nnz"), (data or {}, "orig_nnz")),
        "presolved_rows": _opt(
            (mat, "presolved_rows"), (tel, "presolved_rows"), (data or {}, "presolved_rows")
        ),
        "presolved_cols": _opt(
            (mat, "presolved_cols"), (tel, "presolved_cols"), (data or {}, "presolved_cols")
        ),
        "presolved_nnz": _opt(
            (mat, "presolved_nnz"), (tel, "presolved_nnz"), (data or {}, "presolved_nnz")
        ),
        "root_bound_after_cuts": _opt(
            (search_tel, "root_bound_after_cuts"),
            (tel, "root_bound_after_cuts"),
            (data or {}, "root_bound_after_cuts"),
        ),
        "time_to_first_feasible_s": _opt(
            (search_tel, "time_to_first_feasible_s"),
            (tel, "time_to_first_feasible_s"),
            (data or {}, "time_to_first_feasible_s"),
        ),
        "lp_refactorizations": _opt(
            (lp_tel, "refactorizations"),
            (tel, "lp_refactorizations"),
            (data or {}, "lp_refactorizations"),
        ),
        "strong_branch_time_s": _opt(
            (search_tel, "strong_branch_time_s"),
            (tel, "strong_branch_time_s"),
            (phases, "strong_branch_time_s"),
            (data or {}, "strong_branch_time_s"),
        ),
        "work_units": work_units,
        "cpu_time_s": proc.cpu_time_s,
        "peak_rss_mb": proc.peak_rss_mb,
        "exit_code": proc.returncode,
        "signal_name": proc.signal_name,
        "cpu_starved": cpu_starved,
        "sense": sense,
        "error": error,
    }


def run_rust_solver(
    mps: Path,
    time_limit: float,
    seed: int,
    workdir: Path,
    *,
    solver_bin: Path | None = None,
    disable: str | None = None,
    enable: str | None = None,
    deterministic: bool = False,
    node_limit: int | None = None,
    lp_iteration_limit: int | None = None,
    work_limit: int | None = None,
    watchdog_s: float | None = None,
    heartbeat_s: float | None = 1.0,
    threads: int = 1,
) -> tuple[dict, Path | None]:
    bin_path = solver_bin if solver_bin is not None else RUST_SOLVER_BIN
    if not bin_path.exists():
        raise RuntimeError(f"Rust solver binary missing at {bin_path}; run `cargo build --release`")
    sol_path = workdir / "solver.sol"
    json_path = workdir / "solver.json"
    trace_path = workdir / "solver.trace.jsonl"
    cmd = [
        str(bin_path),
        "solve",
        str(mps),
        "--time-limit",
        str(time_limit),
        "--threads",
        str(threads),
        "--seed",
        str(seed),
        "--sol-out",
        str(sol_path),
        "--json-out",
        str(json_path),
        "--trace-jsonl",
        str(trace_path),
        "--quiet",
    ]
    if heartbeat_s is not None and solver_supports_flag(bin_path, "--heartbeat-s"):
        cmd.extend(["--heartbeat-s", str(heartbeat_s)])
    if disable:
        cmd.extend(["--disable", disable])
    if enable:
        cmd.extend(["--enable", enable])
    if deterministic:
        cmd.append("--deterministic")
    if node_limit is not None:
        cmd.extend(["--node-limit", str(node_limit)])
    if lp_iteration_limit is not None:
        cmd.extend(["--lp-iteration-limit", str(lp_iteration_limit)])
    if work_limit is not None:
        cmd.extend(["--work-limit", str(work_limit)])

    if watchdog_s is not None:
        watchdog = watchdog_s
    elif deterministic:
        watchdog = max(time_limit * 4.0, 60.0)
    else:
        watchdog = max(time_limit + 30.0, 35.0)

    proc = run_subprocess_measured(cmd, cwd=workdir, timeout_s=watchdog)
    res = parse_rust_solver_output(
        proc,
        json_path,
        trace_path,
        watchdog_s=watchdog,
        threads=threads,
        mps_sense=parse_mps_obj_sense(mps),
    )
    return res, (sol_path if sol_path.exists() else None)


def parse_highs_model_status(ms: str) -> str:
    low = ms.strip().lower()
    if low == "optimal":
        return "OPTIMAL"
    if "infeasible" in low and "unbounded" in low:
        return "INFEASIBLE_OR_UNBOUNDED"
    if low == "infeasible":
        return "INFEASIBLE"
    if low == "unbounded":
        return "UNBOUNDED"
    if "time limit" in low:
        return "TIME_LIMIT"
    return "UNKNOWN"


def highs_available() -> bool:
    if shutil.which("highs") is not None:
        return True
    try:
        import highspy  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


def _parse_finite_float(tok: str) -> float | None:
    s = tok.strip()
    if not s or s.lower() in ("inf", "+inf", "-inf", "large", "nan", "-", "--", "infinite"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val) or abs(val) >= 1e19:
        return None
    return val


_RE_HIGHS_ORIG = re.compile(
    r"(?:MIP|LP)\s+\S+\s+has\s+(\d+)\s+rows?;\s+(\d+)\s+cols?;\s+(\d+)\s+nonzeros?"
)
_RE_HIGHS_PRE_RED = re.compile(
    r"Presolve reductions:\s+rows\s+(\d+)\([^)]*\);\s+columns\s+(\d+)\([^)]*\);\s+nonzeros\s+(\d+)\([^)]*\)"
)
_RE_HIGHS_NODE_ROW = re.compile(
    r"^\s*(?:[A-Za-z]\s+)?(\d+)\s+\d+\s+\d+\s+[0-9.]+%\s+"
    r"([+-]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf))\s+"
    r"([+-]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf))\s+"
    r"(?:[0-9.]+%|Large|inf)\s+(\d+)\s+\d+\s+\d+\s+(\d+)\s+([0-9.]+)s"
)


def parse_highs_log(out: str) -> dict:
    """Extracts rich telemetry metrics from HiGHS CLI stdout/stderr."""
    orig_rows: int | None = None
    orig_cols: int | None = None
    orig_nnz: int | None = None
    presolved_rows: int | None = None
    presolved_cols: int | None = None
    presolved_nnz: int | None = None
    presolve_s: float | None = None
    internal_time_s: float | None = None
    nodes: int | None = None
    lp_iters: int | None = None
    primal_dual_integral: float | None = None
    root_lp_bound: float | None = None
    root_bound_after_cuts: float | None = None
    time_to_first_feasible_s: float | None = None
    cuts_applied: int | None = None
    presolve_solved = False
    dual_report: float | None = None

    lines = out.splitlines()
    prev_cuts = 0
    accum_cuts = 0
    saw_node_row = False

    for idx, line in enumerate(lines):
        if orig_rows is None and (m := _RE_HIGHS_ORIG.search(line)):
            orig_rows, orig_cols, orig_nnz = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m := _RE_HIGHS_PRE_RED.search(line):
            presolved_rows, presolved_cols, presolved_nnz = (
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
            )
        if (
            "Presolve: Optimal" in line
            or "Presolve: Infeasible" in line
            or "Presolve: Unbounded" in line
        ):
            presolve_solved = True
            presolved_rows, presolved_cols, presolved_nnz = 0, 0, 0

        if m := _RE_HIGHS_NODE_ROW.match(line):
            saw_node_row = True
            n_proc = int(m.group(1))
            bound = _parse_finite_float(m.group(2))
            sol_val = _parse_finite_float(m.group(3))
            cuts = int(m.group(4))
            iters = int(m.group(5))
            t_s = float(m.group(6))
            if cuts < prev_cuts:
                accum_cuts += prev_cuts
            prev_cuts = cuts
            if sol_val is not None and time_to_first_feasible_s is None:
                time_to_first_feasible_s = t_s
            if n_proc == 0 and bound is not None:
                if cuts == 0 and iters > 0 and root_lp_bound is None:
                    root_lp_bound = bound
                root_bound_after_cuts = bound

        if m := re.match(r"^\s*Timing\s+([0-9.]+)\s*$", line):
            internal_time_s = float(m.group(1))
        elif m := re.match(r"^\s*([0-9.]+)\s+\(Presolve\)\s*$", line):
            presolve_s = float(m.group(1))
            # If HiGHS breaks out main MIP vs subMIP presolve right underneath, use main MIP presolve time.
            if idx + 1 < len(lines):
                m_mip = re.match(r"^\s*MIP\s+time\s+\[calls\]\s*=\s*([0-9.]+)", lines[idx + 1])
                if m_mip:
                    presolve_s = float(m_mip.group(1))
        elif m := re.match(r"^\s*Nodes\s+(\d+)\s*$", line):
            nodes = int(m.group(1))
        elif m := re.match(r"^\s*(?:LP|Simplex)\s+iterations\s+(\d+)\s*$", line):
            lp_iters = int(m.group(1))
        elif m := re.match(r"^\s*P-D integral\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$", line):
            primal_dual_integral = _parse_finite_float(m.group(1))
        elif m := re.match(r"^\s*Dual bound\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$", line):
            dual_report = _parse_finite_float(m.group(1))

    if saw_node_row:
        cuts_applied = accum_cuts + prev_cuts
    if presolve_solved and root_lp_bound is None and dual_report is not None:
        root_lp_bound = dual_report
    if root_bound_after_cuts is None and root_lp_bound is not None:
        root_bound_after_cuts = root_lp_bound

    return {
        "internal_time_s": internal_time_s,
        "nodes": nodes,
        "lp_iters": lp_iters,
        "cuts_applied": cuts_applied,
        "presolve_s": presolve_s,
        "primal_dual_integral": primal_dual_integral,
        "root_lp_bound": root_lp_bound,
        "root_bound_after_cuts": root_bound_after_cuts,
        "time_to_first_feasible_s": time_to_first_feasible_s,
        "orig_rows": orig_rows,
        "orig_cols": orig_cols,
        "orig_nnz": orig_nnz,
        "presolved_rows": presolved_rows,
        "presolved_cols": presolved_cols,
        "presolved_nnz": presolved_nnz,
        "dual_report": dual_report,
    }


def _run_highspy(
    mps: Path,
    time_limit: float,
    seed: int,
    workdir: Path,
    rival_gap: float | None = None,
) -> tuple[dict, Path | None]:
    import highspy  # type: ignore[import-not-found]

    miplib_sol = workdir / "highs.sol"
    t0 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(seed))
    if rival_gap is not None:
        h.setOptionValue("mip_rel_gap", float(rival_gap))
    read_status = h.readModel(str(mps))
    if read_status != highspy.HighsStatus.kOk:
        return (
            {
                "status": "ERROR",
                "primal": None,
                "dual": None,
                "nodes": None,
                "wall_time_s": time.perf_counter() - t0,
                "error": f"highspy readModel failed: {read_status}",
            },
            None,
        )
    h.run()
    elapsed = time.perf_counter() - t0
    ms_str = h.modelStatusToString(h.getModelStatus())
    status = parse_highs_model_status(ms_str)
    info = h.getInfo()
    has_feasible = int(info.primal_solution_status) == int(highspy.SolutionStatus.kSolutionStatusFeasible)
    primal = float(info.objective_function_value) if has_feasible and math.isfinite(info.objective_function_value) else None
    dual = float(info.mip_dual_bound) if math.isfinite(info.mip_dual_bound) and abs(info.mip_dual_bound) < 1e30 else None
    if status == "OPTIMAL" and primal is not None and dual is None:
        dual = primal
    nodes = int(info.mip_node_count) if info.mip_node_count >= 0 else None
    lp_iters = int(info.simplex_iteration_count) if getattr(info, "simplex_iteration_count", -1) >= 0 else None
    pdi_raw = getattr(info, "primal_dual_integral", None)
    pdi = float(pdi_raw) if pdi_raw is not None and math.isfinite(pdi_raw) else None
    if has_feasible:
        sol = h.getSolution()
        lp = h.getLp()
        vals: dict[str, float] = {}
        for j, val in enumerate(sol.col_value):
            cname = lp.col_names_[j] if j < len(lp.col_names_) and lp.col_names_[j] else f"c{j}"
            vals[cname] = float(val)
        write_miplib_sol(miplib_sol, primal, vals)
    return (
        {
            "status": status,
            "primal": primal,
            "dual": dual,
            "nodes": nodes,
            "lp_iters": lp_iters,
            "primal_dual_integral": pdi,
            "wall_time_s": elapsed,
            "sense": parse_mps_obj_sense(mps),
            "error": None,
        },
        miplib_sol if miplib_sol.exists() else None,
    )


def build_highs_cmd(
    mps: Path,
    time_limit: float,
    seed: int,
    raw_sol: Path,
    workdir: Path,
    rival_gap: float | None = None,
) -> list[str]:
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
    if rival_gap is not None:
        opt_file = workdir / "highs_rival_gap.opt"
        opt_file.write_text(f"mip_rel_gap = {rival_gap}\n", encoding="utf-8")
        cmd.extend(["--options_file", str(opt_file)])
    return cmd


def run_highs(
    mps: Path,
    time_limit: float,
    seed: int,
    workdir: Path,
    rival_gap: float | None = None,
) -> tuple[dict, Path | None]:
    if shutil.which("highs") is None:
        return _run_highspy(mps, time_limit, seed, workdir, rival_gap=rival_gap)
    raw_sol = workdir / "highs_raw.sol"
    miplib_sol = workdir / "highs.sol"
    cmd = build_highs_cmd(mps, time_limit, seed, raw_sol, workdir, rival_gap=rival_gap)
    watchdog = max(time_limit + 30.0, 35.0)
    proc = run_subprocess_measured(cmd, cwd=workdir, timeout_s=watchdog)
    elapsed = proc.wall_time_s
    sense = parse_mps_obj_sense(mps)
    cpu_starved = is_cpu_starved(elapsed, proc.cpu_time_s, threads=1)
    if proc.timed_out:
        return (
            {
                "status": "TIMEOUT",
                "primal": None,
                "dual": None,
                "nodes": None,
                "wall_time_s": elapsed,
                "cpu_time_s": proc.cpu_time_s,
                "peak_rss_mb": proc.peak_rss_mb,
                "exit_code": proc.returncode,
                "signal_name": proc.signal_name,
                "cpu_starved": cpu_starved,
                "sense": sense,
                "error": f"highs watchdog timeout after {watchdog:.1f}s",
            },
            None,
        )
    out = proc.stdout + "\n" + proc.stderr
    parsed = parse_highs_log(out)

    status = "UNKNOWN"
    primal: float | None = None
    dual: float | None = None
    nodes: int | None = parsed.get("nodes")
    has_feasible = False

    if raw_sol.exists():
        lines = raw_sol.read_text().splitlines()
        for idx, line in enumerate(lines):
            if line.strip() == "Model status" and idx + 1 < len(lines):
                status = parse_highs_model_status(lines[idx + 1])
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
                if line.startswith("# Dual") or line.startswith("# Basis"):
                    break
                if line.startswith("# Columns"):
                    in_cols = True
                    continue
                if line.startswith("# Rows"):
                    break
                if in_cols and line.strip():
                    parts = line.split()
                    if len(parts) >= 2:
                        vals[parts[0]] = float(parts[1])
            write_miplib_sol(miplib_sol, primal, vals)

    if dual is None and parsed.get("dual_report") is not None:
        dual = parsed["dual_report"]
    if nodes is None:
        m_nodes = re.search(r"Nodes\s+(\d+)", out)
        if m_nodes:
            nodes = int(m_nodes.group(1))
    if status == "UNKNOWN":
        m_ms = re.search(r"Model status\s*:\s*(.+)", out)
        if not m_ms:
            m_ms = re.search(r"^\s*Status\s+(.+?)\s*$", out, re.MULTILINE)
        if m_ms:
            status = parse_highs_model_status(m_ms.group(1))
        elif "Time limit reached" in out or "Parser reached timeout" in out:
            status = "TIME_LIMIT"

    if not has_feasible:
        primal = None

    err = None
    if proc.returncode is not None and proc.returncode < 0:
        status = "KILLED"
        err = f"highs killed by {proc.signal_name or f'SIG{-proc.returncode}'} (exit={proc.returncode})"
    elif proc.returncode not in (0, 1) and status != "TIME_LIMIT":
        err = f"highs exit={proc.returncode}"

    return (
        {
            "status": status,
            "primal": primal,
            "dual": dual,
            "nodes": nodes,
            "wall_time_s": elapsed,
            "internal_time_s": parsed.get("internal_time_s"),
            "lp_iters": parsed.get("lp_iters"),
            "cuts_applied": parsed.get("cuts_applied"),
            "presolve_s": parsed.get("presolve_s"),
            "primal_dual_integral": parsed.get("primal_dual_integral"),
            "root_lp_bound": parsed.get("root_lp_bound"),
            "root_bound_after_cuts": parsed.get("root_bound_after_cuts"),
            "time_to_first_feasible_s": parsed.get("time_to_first_feasible_s"),
            "orig_rows": parsed.get("orig_rows"),
            "orig_cols": parsed.get("orig_cols"),
            "orig_nnz": parsed.get("orig_nnz"),
            "presolved_rows": parsed.get("presolved_rows"),
            "presolved_cols": parsed.get("presolved_cols"),
            "presolved_nnz": parsed.get("presolved_nnz"),
            "cpu_time_s": proc.cpu_time_s,
            "peak_rss_mb": proc.peak_rss_mb,
            "exit_code": proc.returncode,
            "signal_name": proc.signal_name,
            "cpu_starved": cpu_starved,
            "sense": sense,
            "error": err,
        },
        miplib_sol if miplib_sol.exists() else None,
    )


def parse_scip_log(out: str) -> dict:
    """Extracts status, bounds, and rich telemetry from SCIP stdout (including `display statistics`)."""
    status = "UNKNOWN"
    m_stat = re.search(r"SCIP Status\s*:\s*(.+)", out)
    if m_stat:
        st = m_stat.group(1).lower()
        if "optimal solution found" in st:
            status = "OPTIMAL"
        elif "infeasible" in st and "unbounded" in st:
            status = "INFEASIBLE_OR_UNBOUNDED"
        elif "infeasible" in st:
            status = "INFEASIBLE"
        elif "unbounded" in st:
            status = "UNBOUNDED"
        elif "time limit" in st:
            status = "TIME_LIMIT"
        elif "node limit" in st:
            status = "NODE_LIMIT"

    primal: float | None = None
    dual: float | None = None
    nodes: int | None = None
    internal_time_s: float | None = None
    parse_s: float | None = None
    presolve_s: float | None = None
    root_lp_s: float | None = None
    cuts_s: float | None = None
    heuristics_s: float | None = None
    lp_iters: int | None = None
    cuts_applied: int | None = None
    primal_dual_integral: float | None = None
    root_lp_bound: float | None = None
    root_bound_after_cuts: float | None = None
    time_to_first_feasible_s: float | None = None
    strong_branch_time_s: float | None = None
    orig_rows: int | None = None
    orig_cols: int | None = None
    presolved_rows: int | None = None
    presolved_cols: int | None = None
    presolved_nnz: int | None = None
    presolve_solved = False

    m_p = re.search(r"Primal Bound\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
    if m_p:
        primal = _parse_finite_float(m_p.group(1))
    m_d = re.search(r"Dual Bound\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
    if m_d:
        dual = _parse_finite_float(m_d.group(1))
    m_n = re.search(r"Solving Nodes\s*:\s*(\d+)", out)
    if m_n:
        nodes = int(m_n.group(1))
    m_st = re.search(r"Solving Time \(sec\)\s*:\s*([0-9.]+)", out)
    if m_st:
        internal_time_s = float(m_st.group(1))
    m_pt = re.search(r"Presolving Time\s*:\s*([0-9.]+)", out)
    if m_pt:
        presolve_s = float(m_pt.group(1))

    if (
        "presolving solved problem" in out
        or "presolving detected infeasibility" in out
        or "presolving detected unboundedness" in out
    ):
        presolve_solved = True

    m_orig_line = re.search(
        r"original problem has\s+(\d+)\s+variables.*?and\s+(\d+)\s+constraints", out
    )
    if m_orig_line:
        orig_cols = int(m_orig_line.group(1))
        orig_rows = int(m_orig_line.group(2))
    m_pre_line = re.search(
        r"presolved problem has\s+(\d+)\s+variables.*?and\s+(\d+)\s+constraints", out
    )
    if m_pre_line:
        presolved_cols = int(m_pre_line.group(1))
        presolved_rows = int(m_pre_line.group(2))

    # Section-aware scan of `display statistics` output
    section: str | None = None
    lp_iter_sum = 0
    saw_lp_section = False
    cutsel_applied = 0
    saw_cutsel = False
    sep_applied = 0
    saw_sep = False
    sep_time = 0.0
    heur_time = 0.0
    saw_heur = False

    for line in out.splitlines():
        if line.startswith("Total Time"):
            section = "total_time"
            if internal_time_s is None:
                m_tt = re.search(r"Total Time\s*:\s*([0-9.]+)", line)
                if m_tt:
                    internal_time_s = float(m_tt.group(1))
            continue
        elif line.startswith("Original Problem"):
            section = "orig_problem"
            continue
        elif line.startswith("Presolved Problem"):
            section = "presolved_problem"
            continue
        elif line.startswith("Separators"):
            section = "separators"
            saw_sep = True
            continue
        elif line.startswith("Cutselectors"):
            section = "cutselectors"
            saw_cutsel = True
            continue
        elif line.startswith("Primal Heuristics"):
            section = "heuristics"
            saw_heur = True
            continue
        elif line.startswith("LP ") or line.startswith("LP\t") or line.startswith("LP:"):
            section = "lp"
            saw_lp_section = True
            continue
        elif line.startswith("Root Node"):
            section = "root_node"
            continue
        elif line.startswith("Solution "):
            section = "solution"
            continue
        elif line.startswith("Integrals"):
            section = "integrals"
            continue
        elif line and not line[0].isspace() and ":" in line:
            section = None
            continue

        if section == "total_time":
            if m := re.match(r"^\s*reading\s*:\s*([0-9.]+)", line):
                parse_s = float(m.group(1))
            elif presolve_s is None and (m := re.match(r"^\s*presolving\s*:\s*([0-9.]+)", line)):
                presolve_s = float(m.group(1))
        elif section == "orig_problem":
            if m := re.match(r"^\s*Variables\s*:\s*(\d+)", line):
                orig_cols = int(m.group(1))
            elif m := re.match(r"^\s*Constraints\s*:\s*(\d+)\s+initial", line):
                orig_rows = int(m.group(1))
        elif section == "presolved_problem":
            if m := re.match(r"^\s*Variables\s*:\s*(\d+)", line):
                presolved_cols = int(m.group(1))
            elif m := re.match(r"^\s*Constraints\s*:\s*(\d+)\s+initial", line):
                presolved_rows = int(m.group(1))
            elif m := re.match(r"^\s*Nonzeros\s*:\s*(\d+)\s+constraint", line):
                presolved_nnz = int(m.group(1))
        elif section == "separators":
            stripped = line.strip()
            if not stripped or stripped.startswith(">"):
                continue
            if ":" in stripped:
                name_part, rest = stripped.split(":", 1)
                toks = rest.split()
                if toks:
                    t_val = _parse_finite_float(toks[0])
                    if t_val is not None:
                        sep_time += t_val
                if name_part.strip() != "cut pool" and len(toks) >= 10 and toks[9].isdigit():
                    sep_applied += int(toks[9])
        elif section == "cutselectors":
            if ":" in line:
                _, rest = line.split(":", 1)
                toks = rest.split()
                if len(toks) >= 6:
                    t_val = _parse_finite_float(toks[0])
                    if t_val is not None:
                        sep_time += t_val
                    if toks[4].isdigit() and toks[5].isdigit():
                        cutsel_applied += int(toks[4]) + int(toks[5])
        elif section == "heuristics":
            if ":" in line:
                _, rest = line.split(":", 1)
                toks = rest.split()
                if toks:
                    t_val = _parse_finite_float(toks[0])
                    if t_val is not None:
                        heur_time += t_val
        elif section == "lp":
            # Exclude "(at root node)" sub-row under strong branching to avoid double counting.
            m_lp = re.match(
                r"^\s*(primal LP|dual LP|lex dual LP|barrier LP|resolve instable|"
                r"diving/probing LP|strong branching|conflict analysis)\s*:\s*"
                r"([0-9.]+)\s+(\d+)\s+(\d+)",
                line,
            )
            if m_lp:
                kind = m_lp.group(1)
                t_val = float(m_lp.group(2))
                iters = int(m_lp.group(4))
                lp_iter_sum += iters
                if kind == "strong branching":
                    strong_branch_time_s = t_val
        elif section == "root_node":
            if m := re.match(
                r"^\s*First LP value\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", line
            ):
                root_lp_bound = _parse_finite_float(m.group(1))
            elif m := re.match(r"^\s*First LP Time\s*:\s*([0-9.]+)", line):
                root_lp_s = float(m.group(1))
            elif m := re.match(
                r"^\s*Final Dual Bound\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", line
            ):
                root_bound_after_cuts = _parse_finite_float(m.group(1))
        elif section == "solution":
            if m := re.search(r"First Solution\s*:.*?\b([0-9.]+)\s+seconds", line):
                time_to_first_feasible_s = float(m.group(1))
        elif section == "integrals":
            # SCIP reports primal-dual integral in percentage-seconds (100 * integral_0^T gamma(t) dt).
            # Divide by 100.0 so units match Berthold [0, 1] * seconds used by solver and HiGHS.
            if m := re.match(
                r"^\s*primal-dual\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", line
            ):
                pdi_pct_s = _parse_finite_float(m.group(1))
                if pdi_pct_s is not None:
                    primal_dual_integral = pdi_pct_s / 100.0

    if presolve_solved:
        presolved_rows, presolved_cols, presolved_nnz = 0, 0, 0
    if saw_lp_section:
        lp_iters = lp_iter_sum
    if saw_cutsel:
        cuts_applied = cutsel_applied
    elif saw_sep:
        cuts_applied = sep_applied
    if saw_sep or saw_cutsel:
        cuts_s = round(sep_time, 6)
    if saw_heur:
        heuristics_s = round(heur_time, 6)
    if root_bound_after_cuts is None and root_lp_bound is not None:
        # SCIP prints `Final Dual Bound : -` when solving or stopping at the root node (nodes <= 1)
        # without branching; in that case `dual` is the post-cut root bound. Never silently fall
        # back to `root_lp_bound` when SCIP branched (nodes > 1) and omitted `Final Dual Bound`.
        if nodes is not None and nodes <= 1 and dual is not None:
            root_bound_after_cuts = dual

    return {
        "status": status,
        "primal": primal,
        "dual": dual,
        "nodes": nodes,
        "internal_time_s": internal_time_s,
        "parse_s": parse_s,
        "presolve_s": presolve_s,
        "root_lp_s": root_lp_s,
        "cuts_s": cuts_s,
        "heuristics_s": heuristics_s,
        "lp_iters": lp_iters,
        "cuts_applied": cuts_applied,
        "primal_dual_integral": primal_dual_integral,
        "root_lp_bound": root_lp_bound,
        "root_bound_after_cuts": root_bound_after_cuts,
        "time_to_first_feasible_s": time_to_first_feasible_s,
        "strong_branch_time_s": strong_branch_time_s,
        "orig_rows": orig_rows,
        "orig_cols": orig_cols,
        "orig_nnz": None,
        "presolved_rows": presolved_rows,
        "presolved_cols": presolved_cols,
        "presolved_nnz": presolved_nnz,
        "presolve_solved": presolve_solved,
    }


def build_scip_cmd(
    mps: Path,
    time_limit: float,
    seed: int,
    raw_sol: Path,
    rival_gap: float | None = None,
) -> list[str]:
    cmd = [
        "scip",
        "-r",
        str(seed),
        "-c",
        f"set limits time {time_limit}",
        "-c",
        "set parallel maxnthreads 1",
    ]
    if rival_gap is not None:
        cmd.extend(["-c", f"set limits gap {rival_gap}"])
    cmd.extend(
        [
            "-c",
            f"read {mps}",
            "-c",
            "optimize",
            "-c",
            f"write solution {raw_sol}",
            "-c",
            "display statistics",
            "-c",
            "quit",
        ]
    )
    return cmd


def run_scip(
    mps: Path,
    time_limit: float,
    seed: int,
    workdir: Path,
    rival_gap: float | None = None,
) -> tuple[dict, Path | None]:
    raw_sol = workdir / "scip_raw.sol"
    miplib_sol = workdir / "scip.sol"
    cmd = build_scip_cmd(mps, time_limit, seed, raw_sol, rival_gap=rival_gap)
    watchdog = max(time_limit + 30.0, 35.0)
    proc = run_subprocess_measured(cmd, cwd=workdir, timeout_s=watchdog)
    elapsed = proc.wall_time_s
    sense = parse_mps_obj_sense(mps)
    cpu_starved = is_cpu_starved(elapsed, proc.cpu_time_s, threads=1)
    if proc.timed_out:
        return (
            {
                "status": "TIMEOUT",
                "primal": None,
                "dual": None,
                "nodes": None,
                "wall_time_s": elapsed,
                "cpu_time_s": proc.cpu_time_s,
                "peak_rss_mb": proc.peak_rss_mb,
                "exit_code": proc.returncode,
                "signal_name": proc.signal_name,
                "cpu_starved": cpu_starved,
                "sense": sense,
                "error": f"scip watchdog timeout after {watchdog:.1f}s",
            },
            None,
        )
    out = proc.stdout + "\n" + proc.stderr
    parsed = parse_scip_log(out)
    primal = parsed["primal"]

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

    parsed["wall_time_s"] = elapsed
    parsed["cpu_time_s"] = proc.cpu_time_s
    parsed["peak_rss_mb"] = proc.peak_rss_mb
    parsed["exit_code"] = proc.returncode
    parsed["signal_name"] = proc.signal_name
    parsed["cpu_starved"] = cpu_starved
    parsed["sense"] = sense
    if proc.returncode is not None and proc.returncode < 0:
        parsed["status"] = "KILLED"
        parsed["error"] = f"scip killed by {proc.signal_name or f'SIG{-proc.returncode}'} (exit={proc.returncode})"
    else:
        parsed["error"] = None if proc.returncode == 0 else f"scip exit={proc.returncode}"
    return (
        parsed,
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
    watchdog = max(time_limit + 30.0, 35.0)
    proc = run_subprocess_measured(cmd, cwd=workdir, timeout_s=watchdog)
    elapsed = proc.wall_time_s
    sense = parse_mps_obj_sense(mps)
    cpu_starved = is_cpu_starved(elapsed, proc.cpu_time_s, threads=1)
    if proc.timed_out:
        return (
            {
                "status": "TIMEOUT",
                "primal": None,
                "dual": None,
                "nodes": None,
                "wall_time_s": elapsed,
                "cpu_time_s": proc.cpu_time_s,
                "peak_rss_mb": proc.peak_rss_mb,
                "exit_code": proc.returncode,
                "signal_name": proc.signal_name,
                "cpu_starved": cpu_starved,
                "sense": sense,
                "error": f"cbc watchdog timeout after {watchdog:.1f}s",
            },
            None,
        )
    out = proc.stdout + "\n" + proc.stderr

    status = "UNKNOWN"
    out_low = out.lower()
    if "Result - Optimal solution found" in out:
        status = "OPTIMAL"
    elif "infeasible or unbounded" in out_low or "unbounded or infeasible" in out_low:
        status = "INFEASIBLE_OR_UNBOUNDED"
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

    cbc_err: str | None = None
    if proc.returncode is not None and proc.returncode < 0:
        status = "KILLED"
        cbc_err = f"cbc killed by {proc.signal_name or f'SIG{-proc.returncode}'} (exit={proc.returncode})"
    elif proc.returncode != 0:
        cbc_err = f"cbc exit={proc.returncode}"

    return (
        {
            "status": status,
            "primal": primal,
            "dual": dual,
            "nodes": nodes,
            "wall_time_s": elapsed,
            "cpu_time_s": proc.cpu_time_s,
            "peak_rss_mb": proc.peak_rss_mb,
            "exit_code": proc.returncode,
            "signal_name": proc.signal_name,
            "cpu_starved": cpu_starved,
            "sense": sense,
            "error": cbc_err,
        },
        miplib_sol if miplib_sol.exists() else None,
    )


POPSO_DEFAULT_REL_GAP = 1e-6


def find_popso_bin() -> str | None:
    found = shutil.which("popso")
    if found:
        return found
    venv_bin = ROOT / ".venv" / "bin" / "popso"
    if venv_bin.exists() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return None


def parse_popso_status(raw: str) -> str:
    up = raw.strip().upper().replace(" ", "_")
    if up in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED", "INFEASIBLE_OR_UNBOUNDED"):
        return up
    if up in ("INF_OR_UNBD", "INFEASIBLE_OR_UNBD", "UNBOUNDED_OR_INFEASIBLE"):
        return "INFEASIBLE_OR_UNBOUNDED"
    if up in ("TIME_LIMIT", "TIMELIMIT"):
        return "TIME_LIMIT"
    if up in ("NODE_LIMIT", "NODELIMIT"):
        return "NODE_LIMIT"
    if up in ("MEM_LIMIT", "MEMORY_LIMIT"):
        return "MEMORY_LIMIT"
    if up == "INTERRUPTED":
        return "INTERRUPTED"
    return "UNKNOWN"


def _parse_finite_float_token(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in ("", "-", "none", "null", "inf", "+inf", "-inf", "nan"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_popso_log(out: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    m_read = re.search(r"read in\s+([0-9.]+)s", out)
    if m_read:
        parsed["parse_s"] = float(m_read.group(1))

    m_rootstat = re.search(
        r"ROOTSTAT\s+bound=(\S+)\s+lp=(\S+)\s+nodelp=(\S+)\s+rounds=(\d+)\s+cuts=(\d+)\s+rows=(\d+)\s+time=([0-9.]+)",
        out,
    )
    if m_rootstat:
        parsed["root_bound_after_cuts"] = _parse_finite_float_token(m_rootstat.group(1))
        parsed["root_lp_bound"] = _parse_finite_float_token(m_rootstat.group(2))
        parsed["root_node_lp_bound"] = _parse_finite_float_token(m_rootstat.group(3))
        parsed["root_cut_rounds"] = int(m_rootstat.group(4))
        parsed["cuts_applied"] = int(m_rootstat.group(5))
        parsed["root_cut_rows"] = int(m_rootstat.group(6))
        parsed["root_time_s"] = float(m_rootstat.group(7))

    m_rt = re.search(
        r"Root time:\s*([0-9.]+)s:\s*first LP\s+([0-9.]+),\s*cut separation\s+([0-9.]+),\s*"
        r"cut re-solves\s+([0-9.]+),\s*rest of the cut loops\s+([0-9.]+),\s*"
        r"heuristics\s+([0-9.]+),\s*strong branching\s+([0-9.]+),\s*symmetry\s+([0-9.]+),\s*other\s+([0-9.]+)",
        out,
    )
    if m_rt:
        parsed["root_total_s"] = float(m_rt.group(1))
        parsed["root_lp_s"] = float(m_rt.group(2))
        parsed["cut_sep_s"] = float(m_rt.group(3))
        parsed["cut_resolve_s"] = float(m_rt.group(4))
        parsed["cut_rest_s"] = float(m_rt.group(5))
        parsed["cuts_s"] = parsed["cut_sep_s"] + parsed["cut_resolve_s"] + parsed["cut_rest_s"]
        parsed["heuristics_s"] = float(m_rt.group(6))
        parsed["strong_branch_time_s"] = float(m_rt.group(7))
        parsed["symmetry_s"] = float(m_rt.group(8))
        parsed["root_other_s"] = float(m_rt.group(9))

    m_work = re.search(r"^\s*Work:\s*(\d+)\s*$", out, re.MULTILINE)
    if m_work:
        parsed["work_units"] = int(m_work.group(1))

    m_status = re.search(r"^\s*Status:\s*(\S+)\s*$", out, re.MULTILINE)
    if m_status:
        parsed["status"] = parse_popso_status(m_status.group(1))
    m_obj = re.search(r"^\s*Objective:\s*(\S+)\s*$", out, re.MULTILINE)
    if m_obj:
        parsed["primal"] = _parse_finite_float_token(m_obj.group(1))
    m_bnd = re.search(r"^\s*Bound:\s*(\S+)\s*$", out, re.MULTILINE)
    if m_bnd:
        parsed["dual"] = _parse_finite_float_token(m_bnd.group(1))
    m_nodes = re.search(r"^\s*Nodes:\s*(\d+)\s*$", out, re.MULTILINE)
    if m_nodes:
        parsed["nodes"] = int(m_nodes.group(1))
    m_iters = re.search(r"^\s*LP iterations:\s*(\d+)\s*$", out, re.MULTILINE)
    if m_iters:
        parsed["lp_iters"] = int(m_iters.group(1))
    m_time = re.search(r"^\s*Time:\s*([0-9.]+)s", out, re.MULTILINE)
    if m_time:
        parsed["internal_time_s"] = float(m_time.group(1))
    return parsed


def parse_popso_sol_file(raw_sol: Path) -> dict[str, float]:
    vals: dict[str, float] = {}
    for line in raw_sol.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                vals[parts[0]] = float(parts[1])
            except ValueError:
                continue
    return vals


def build_popso_cmd(
    mps: Path,
    time_limit: float,
    seed: int,
    raw_sol: Path,
    profile_json: Path,
    *,
    rival_gap: float | None = None,
    popso_bin: str | None = None,
) -> list[str]:
    exe = popso_bin or find_popso_bin() or "popso"
    eff_gap = float(rival_gap) if rival_gap is not None else POPSO_DEFAULT_REL_GAP
    return [
        exe,
        str(mps),
        "--threads",
        "1",
        "--time-limit",
        str(time_limit),
        "--seed",
        str(seed),
        "--gap",
        str(eff_gap),
        "--sol",
        str(raw_sol),
        "--profile",
        str(profile_json),
        "--verbosity",
        "1",
    ]


def run_popso(
    mps: Path,
    time_limit: float,
    seed: int,
    workdir: Path,
    rival_gap: float | None = None,
) -> tuple[dict, Path | None]:
    raw_sol = workdir / "popso_raw.sol"
    miplib_sol = workdir / "popso.sol"
    profile_path = workdir / "popso_profile.json"
    enriched_json_path = workdir / "popso.json"
    cmd = build_popso_cmd(
        mps,
        time_limit,
        seed,
        raw_sol,
        profile_path,
        rival_gap=rival_gap,
    )
    watchdog = max(time_limit + 30.0, 35.0)
    proc = run_subprocess_measured(cmd, cwd=workdir, timeout_s=watchdog)
    elapsed = proc.wall_time_s
    sense = parse_mps_obj_sense(mps)
    cpu_starved = is_cpu_starved(elapsed, proc.cpu_time_s, threads=1)
    if proc.timed_out:
        return (
            {
                "status": "TIMEOUT",
                "primal": None,
                "dual": None,
                "nodes": None,
                "wall_time_s": elapsed,
                "cpu_time_s": proc.cpu_time_s,
                "peak_rss_mb": proc.peak_rss_mb,
                "exit_code": proc.returncode,
                "signal_name": proc.signal_name,
                "cpu_starved": cpu_starved,
                "sense": sense,
                "error": f"popso watchdog timeout after {watchdog:.1f}s",
            },
            None,
        )

    out = proc.stdout + "\n" + proc.stderr
    parsed = parse_popso_log(out)
    profile: dict[str, Any] = {}
    if profile_path.exists():
        try:
            obj = json.loads(profile_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                profile = obj
        except (OSError, json.JSONDecodeError):
            profile = {}

    if profile or parsed:
        enriched = dict(profile)
        enriched["stdout_parsed"] = parsed
        enriched_json_path.write_text(json.dumps(enriched, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    model_info = profile.get("model") if isinstance(profile.get("model"), dict) else {}
    pre_info = profile.get("presolve") if isinstance(profile.get("presolve"), dict) else {}
    run_info = profile.get("run") if isinstance(profile.get("run"), dict) else {}

    if isinstance(model_info.get("sense"), str):
        sense = normalize_obj_sense(model_info["sense"])

    raw_status = run_info.get("status")
    status = parse_popso_status(str(raw_status)) if isinstance(raw_status, str) else parsed.get("status", "UNKNOWN")

    has_solution = bool(run_info.get("has_solution")) if "has_solution" in run_info else False
    primal: float | None = None
    if isinstance(run_info.get("objective"), (int, float)) and math.isfinite(float(run_info["objective"])):
        primal = float(run_info["objective"])
        has_solution = True
    elif parsed.get("primal") is not None:
        primal = float(parsed["primal"])
        has_solution = True

    dual: float | None = None
    if isinstance(run_info.get("bound"), (int, float)) and math.isfinite(float(run_info["bound"])):
        dual = float(run_info["bound"])
    elif parsed.get("dual") is not None:
        dual = float(parsed["dual"])

    nodes = int(run_info["nodes"]) if isinstance(run_info.get("nodes"), int) else parsed.get("nodes")
    lp_iters = (
        int(run_info["lp_iterations"])
        if isinstance(run_info.get("lp_iterations"), int)
        else parsed.get("lp_iters")
    )
    internal_time_s = (
        float(run_info["time"])
        if isinstance(run_info.get("time"), (int, float)) and math.isfinite(float(run_info["time"]))
        else parsed.get("internal_time_s")
    )
    presolve_s = (
        float(pre_info["time"])
        if isinstance(pre_info.get("time"), (int, float)) and math.isfinite(float(pre_info["time"]))
        else None
    )
    root_bound_after_cuts: float | None = None
    if isinstance(run_info.get("root_bound"), (int, float)) and math.isfinite(float(run_info["root_bound"])):
        root_bound_after_cuts = float(run_info["root_bound"])
    elif parsed.get("root_bound_after_cuts") is not None:
        root_bound_after_cuts = parsed["root_bound_after_cuts"]

    time_to_first_feasible_s: float | None = None
    incumbents = run_info.get("incumbents")
    if isinstance(incumbents, list) and incumbents:
        first_inc = incumbents[0]
        if isinstance(first_inc, dict) and isinstance(first_inc.get("time"), (int, float)):
            t0 = float(first_inc["time"])
            if math.isfinite(t0):
                time_to_first_feasible_s = t0

    if has_solution and raw_sol.exists() and raw_sol.stat().st_size > 0:
        vals = parse_popso_sol_file(raw_sol)
        write_miplib_sol(miplib_sol, primal, vals)

    search_s: float | None = None
    if internal_time_s is not None:
        accounted = (
            (presolve_s or 0.0)
            + (parsed.get("root_lp_s") or 0.0)
            + (parsed.get("cuts_s") or 0.0)
            + (parsed.get("heuristics_s") or 0.0)
        )
        search_s = max(0.0, internal_time_s - accounted)

    popso_err: str | None = None
    if proc.returncode is not None and proc.returncode < 0:
        status = "KILLED"
        popso_err = f"popso killed by {proc.signal_name or f'SIG{-proc.returncode}'} (exit={proc.returncode})"
    elif proc.returncode != 0 and status not in ("TIME_LIMIT", "NODE_LIMIT", "MEMORY_LIMIT"):
        popso_err = f"popso exit={proc.returncode}"

    return (
        {
            "status": status,
            "primal": primal if has_solution else None,
            "dual": dual,
            "nodes": nodes,
            "wall_time_s": elapsed,
            "internal_time_s": internal_time_s,
            "lp_iters": lp_iters,
            "cuts_applied": parsed.get("cuts_applied"),
            "parse_s": parsed.get("parse_s"),
            "presolve_s": presolve_s,
            "root_lp_s": parsed.get("root_lp_s"),
            "cuts_s": parsed.get("cuts_s"),
            "heuristics_s": parsed.get("heuristics_s"),
            "search_s": search_s,
            "root_lp_bound": parsed.get("root_lp_bound"),
            "orig_rows": pre_info.get("rows_before", model_info.get("rows")),
            "orig_cols": pre_info.get("cols_before", model_info.get("cols")),
            "orig_nnz": pre_info.get("nonzeros_before", model_info.get("nonzeros")),
            "presolved_rows": pre_info.get("rows"),
            "presolved_cols": pre_info.get("cols"),
            "presolved_nnz": pre_info.get("nonzeros"),
            "root_bound_after_cuts": root_bound_after_cuts,
            "time_to_first_feasible_s": time_to_first_feasible_s,
            "strong_branch_time_s": parsed.get("strong_branch_time_s"),
            "work_units": parsed.get("work_units"),
            "cpu_time_s": proc.cpu_time_s,
            "peak_rss_mb": proc.peak_rss_mb,
            "exit_code": proc.returncode,
            "signal_name": proc.signal_name,
            "cpu_starved": cpu_starved,
            "sense": sense,
            "error": popso_err,
        },
        miplib_sol if miplib_sol.exists() else None,
    )


SOLVER_ADAPTERS = {
    "edt-solver": run_rust_solver,
    "solver": run_rust_solver,
    "highs": run_highs,
    "scip": run_scip,
    "cbc": run_cbc,
    "popso": run_popso,
}


def verify_solution_files(
    mps: Path,
    sol_path: Path,
    *,
    solver_bin: Path | None = None,
) -> tuple[bool, bool | None, list[str]]:
    errors: list[str] = []
    # 1. Internal independent Rust verifier (`edt-solver check`)
    check_ok = True
    bin_path = solver_bin if solver_bin is not None else RUST_SOLVER_BIN
    if bin_path.exists():
        proc = subprocess.run(
            [str(bin_path), "check", str(mps), str(sol_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            check_ok = False
            errors.append(f"edt-solver check failed: {(proc.stdout + proc.stderr).strip()}")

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


def obj_tol(val_a: float, val_b: float = 0.0) -> float:
    return max(OBJ_ABS_TOL, OBJ_REL_TOL * max(1.0, abs(val_a), abs(val_b)))


def validate_self_consistency(
    status: str,
    primal: float | None,
    dual: float | None,
    has_sol: bool,
    *,
    sense: str = "min",
) -> list[str]:
    """Validates status/bound/solution invariants independent of any external .solu oracle."""
    errors: list[str] = []
    if status in ("ERROR", "UNKNOWN", "TIMEOUT", "KILLED", "INTERRUPTED"):
        errors.append(f"invalid or inconclusive solver status '{status}'")
        return errors

    s = normalize_obj_sense(sense)
    if status == "OPTIMAL":
        if primal is None or not math.isfinite(primal):
            errors.append("claimed OPTIMAL without finite primal bound")
        if dual is None or not math.isfinite(dual):
            errors.append("claimed OPTIMAL without finite dual bound")
        if not has_sol:
            errors.append("claimed OPTIMAL without a verified .sol solution file")
        if primal is not None and dual is not None:
            tol = obj_tol(primal, dual)
            if abs(primal - dual) > tol:
                errors.append(
                    f"claimed OPTIMAL with inconsistent bounds: primal={primal} vs dual={dual} (tol={tol:.2e})"
                )
    elif status == "INFEASIBLE":
        if primal is not None or has_sol:
            errors.append("claimed INFEASIBLE while also reporting a primal solution")

    if primal is not None and dual is not None and math.isfinite(primal) and math.isfinite(dual):
        tol = obj_tol(primal, dual)
        if s == "max":
            if primal > dual + tol:
                errors.append(f"inverted bounds (max): primal={primal} > dual={dual}")
        else:
            if dual > primal + tol:
                errors.append(f"inverted bounds: dual={dual} > primal={primal}")

    return errors


def check_solu_consistency(
    status: str,
    primal: float | None,
    dual: float | None,
    entry: SoluEntry | None,
    *,
    has_sol: bool | None = None,
    sense: str = "min",
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if has_sol is None:
        has_sol = primal is not None
    s = normalize_obj_sense(sense)
    errors.extend(validate_self_consistency(status, primal, dual, has_sol, sense=s))

    if entry is None or entry.kind == "unkn":
        return len(errors) == 0, errors

    if entry.kind == "opt" and entry.value is not None:
        opt = entry.value
        tol = obj_tol(opt)
        if status in ("INFEASIBLE", "UNBOUNDED", "INFEASIBLE_OR_UNBOUNDED"):
            errors.append(f"claimed {status} on known OPTIMAL ({opt})")
        if status == "OPTIMAL":
            if primal is not None and abs(primal - opt) > tol:
                errors.append(f"claimed OPTIMAL primal {primal} != known opt {opt}")
            if dual is not None and abs(dual - opt) > tol:
                errors.append(f"claimed OPTIMAL dual {dual} != known opt {opt}")
        if s == "max":
            if dual is not None and dual < opt - tol:
                errors.append(f"invalid dual bound (max) {dual} < known opt {opt}")
            if primal is not None and primal > opt + tol:
                errors.append(f"impossible primal (max) {primal} > known opt {opt}")
        else:
            if dual is not None and dual > opt + tol:
                errors.append(f"invalid dual bound {dual} > known opt {opt}")
            if primal is not None and primal < opt - tol:
                errors.append(f"impossible primal {primal} < known opt {opt}")
    elif entry.kind == "best" and entry.value is not None:
        bks = entry.value
        tol = obj_tol(bks)
        if status in ("INFEASIBLE", "UNBOUNDED", "INFEASIBLE_OR_UNBOUNDED"):
            errors.append(f"claimed {status} on known feasible BKS ({bks})")
        if s == "max":
            if dual is not None and dual < bks - tol:
                errors.append(f"invalid dual bound (max) {dual} < known BKS {bks}")
        else:
            if dual is not None and dual > bks + tol:
                errors.append(f"invalid dual bound {dual} > known BKS {bks}")
    elif entry.kind == "inf":
        if primal is not None or status in ("OPTIMAL", "UNBOUNDED"):
            errors.append(f"claimed {status}/feasible on known INFEASIBLE instance")
    elif entry.kind == "unbd":
        if status in ("OPTIMAL", "INFEASIBLE"):
            errors.append(f"claimed {status} on known UNBOUNDED instance")
    return len(errors) == 0, errors


def check_cross_solver_consistency(
    all_results: list[RunResult],
    *,
    sense_by_instance: dict[str, str] | None = None,
) -> None:
    """Flags contradictions between solvers evaluated on the same instance."""
    by_inst: dict[str, list[RunResult]] = {}
    for r in all_results:
        by_inst.setdefault(r.instance, []).append(r)

    for inst, rows in by_inst.items():
        if len(rows) < 2:
            continue
        raw_sense = (
            sense_by_instance.get(inst)
            if sense_by_instance is not None and inst in sense_by_instance
            else next((r.sense for r in rows if r.sense), "min")
        )
        s = normalize_obj_sense(raw_sense)
        opt_rows = [
            r
            for r in rows
            if r.status == "OPTIMAL"
            and r.primal is not None
            and r.check_ok
            and r.solu_ok
            and r.solchecker_ok is not False
        ]
        inf_rows = [r for r in rows if r.status == "INFEASIBLE" and r.check_ok and r.solu_ok]

        if opt_rows:
            ref_opt = opt_rows[0].primal
            assert ref_opt is not None
            tol = obj_tol(ref_opt)
            for r in rows:
                if r.status in ("INFEASIBLE", "UNBOUNDED", "INFEASIBLE_OR_UNBOUNDED"):
                    r.errors.append(
                        f"cross-solver contradiction on {inst}: claimed {r.status} while {opt_rows[0].solver} proved OPTIMAL ({ref_opt})"
                    )
                    r.solu_ok = False
                elif r.status == "OPTIMAL" and r.primal is not None and abs(r.primal - ref_opt) > tol:
                    r.errors.append(
                        f"cross-solver contradiction on {inst}: OPTIMAL {r.primal} != {opt_rows[0].solver} OPTIMAL {ref_opt}"
                    )
                    r.solu_ok = False
                elif s == "max":
                    if r.dual is not None and r.dual < ref_opt - tol:
                        r.errors.append(
                            f"cross-solver contradiction on {inst}: dual (max) {r.dual} < {opt_rows[0].solver} OPTIMAL {ref_opt}"
                        )
                        r.solu_ok = False
                    elif r.primal is not None and r.primal > ref_opt + tol:
                        r.errors.append(
                            f"cross-solver contradiction on {inst}: primal (max) {r.primal} > {opt_rows[0].solver} OPTIMAL {ref_opt}"
                        )
                        r.solu_ok = False
                else:
                    if r.dual is not None and r.dual > ref_opt + tol:
                        r.errors.append(
                            f"cross-solver contradiction on {inst}: dual {r.dual} > {opt_rows[0].solver} OPTIMAL {ref_opt}"
                        )
                        r.solu_ok = False
                    elif r.primal is not None and r.primal < ref_opt - tol:
                        r.errors.append(
                            f"cross-solver contradiction on {inst}: primal {r.primal} < {opt_rows[0].solver} OPTIMAL {ref_opt}"
                        )
                        r.solu_ok = False
        if inf_rows:
            for r in rows:
                if r.status in ("OPTIMAL", "UNBOUNDED") or r.primal is not None:
                    r.errors.append(
                        f"cross-solver contradiction on {inst}: claimed {r.status} while {inf_rows[0].solver} proved INFEASIBLE"
                    )
                    r.solu_ok = False


def eval_one(
    mps: Path,
    solver_name: str,
    time_limit: float,
    seed: int,
    solu_map: dict[str, SoluEntry],
    check_repeatability: bool,
    rival_gap: float | None = None,
    solver_bin: Path | None = None,
    artifacts_dir: Path | None = None,
    artifact_name: str | None = None,
    disable: str | None = None,
    enable: str | None = None,
) -> RunResult:
    inst = instance_name(mps)
    adapter = SOLVER_ADAPTERS[solver_name]
    with tempfile.TemporaryDirectory(prefix=f"bench_{solver_name}_") as td:
        workdir = Path(td)
        if is_rust_solver_name(solver_name):
            rust_kwargs: dict[str, Any] = {}
            if solver_bin is not None:
                rust_kwargs["solver_bin"] = solver_bin
            if disable:
                rust_kwargs["disable"] = disable
            if enable:
                rust_kwargs["enable"] = enable
            res, sol_path = adapter(mps, time_limit, seed, workdir, **rust_kwargs)
        elif rival_gap is not None and solver_name in ("highs", "scip", "popso"):
            res, sol_path = adapter(mps, time_limit, seed, workdir, rival_gap=rival_gap)
        else:
            res, sol_path = adapter(mps, time_limit, seed, workdir)
        errors: list[str] = []
        if res.get("error"):
            errors.append(str(res["error"]))

        sense = normalize_obj_sense(res.get("sense") or parse_mps_obj_sense(mps))
        check_ok = True
        solchecker_ok: bool | None = None
        has_sol = sol_path is not None and sol_path.exists() and sol_path.stat().st_size > 0
        if has_sol and sol_path is not None:
            if solver_bin is not None:
                check_ok, solchecker_ok, v_errs = verify_solution_files(
                    mps, sol_path, solver_bin=solver_bin
                )
            else:
                check_ok, solchecker_ok, v_errs = verify_solution_files(mps, sol_path)
            errors.extend(v_errs)

        solu_ok, s_errs = check_solu_consistency(
            res["status"], res["primal"], res["dual"], solu_map.get(inst), has_sol=has_sol, sense=sense
        )
        errors.extend(s_errs)
        if not solu_ok and res["status"] in ("ERROR", "UNKNOWN", "TIMEOUT", "KILLED", "INTERRUPTED"):
            check_ok = False

        if check_repeatability and is_rust_solver_name(solver_name):
            rep_dir = workdir / "rep"
            rep_dir.mkdir(exist_ok=True)
            if solver_bin is not None:
                res2, _ = adapter(mps, time_limit, seed, rep_dir, solver_bin=solver_bin)
            else:
                res2, _ = adapter(mps, time_limit, seed, rep_dir)
            if (
                res2["status"] != res["status"]
                or res2["primal"] != res["primal"]
                or res2["dual"] != res["dual"]
                or res2["nodes"] != res["nodes"]
            ):
                errors.append(f"non-deterministic solver run: {res} vs {res2}")
                check_ok = False

        verification_failed = (not check_ok) or (solchecker_ok is False) or (not solu_ok)
        raw_json_src = (
            workdir / "solver.json"
            if is_rust_solver_name(solver_name)
            else (workdir / "popso.json" if solver_name == "popso" else None)
        )
        raw_json_path, raw_trace_path = persist_raw_artifacts(
            artifacts_dir,
            solver_name,
            artifact_name or artifact_stem(inst),
            json_path=raw_json_src,
            trace_path=workdir / "solver.trace.jsonl" if is_rust_solver_name(solver_name) else None,
            sol_path=sol_path,
            keep_sol=verification_failed,
        )

        gap_pct: float | None = None
        if res["primal"] is not None and res["dual"] is not None:
            denom = max(abs(res["primal"]), abs(res["dual"]), 1e-10)
            gap_pct = abs(res["primal"] - res["dual"]) / denom * 100.0
        elif res["status"] in ("OPTIMAL", "INFEASIBLE") and check_ok and solu_ok:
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
            internal_time_s=res.get("internal_time_s"),
            lp_iters=res.get("lp_iters"),
            cuts_applied=res.get("cuts_applied"),
            parse_s=res.get("parse_s"),
            presolve_s=res.get("presolve_s"),
            root_lp_s=res.get("root_lp_s"),
            cuts_s=res.get("cuts_s"),
            heuristics_s=res.get("heuristics_s"),
            search_s=res.get("search_s"),
            primal_dual_integral=res.get("primal_dual_integral"),
            root_lp_bound=res.get("root_lp_bound"),
            orig_rows=res.get("orig_rows"),
            orig_cols=res.get("orig_cols"),
            orig_nnz=res.get("orig_nnz"),
            presolved_rows=res.get("presolved_rows"),
            presolved_cols=res.get("presolved_cols"),
            presolved_nnz=res.get("presolved_nnz"),
            root_bound_after_cuts=res.get("root_bound_after_cuts"),
            time_to_first_feasible_s=res.get("time_to_first_feasible_s"),
            lp_refactorizations=res.get("lp_refactorizations"),
            strong_branch_time_s=res.get("strong_branch_time_s"),
            work_units=res.get("work_units"),
            cpu_time_s=res.get("cpu_time_s"),
            peak_rss_mb=res.get("peak_rss_mb"),
            exit_code=res.get("exit_code"),
            signal_name=res.get("signal_name"),
            cpu_starved=bool(res.get("cpu_starved", False)),
            sense=sense,
            raw_json_path=raw_json_path,
            raw_trace_path=raw_trace_path,
        )


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _parse_opt_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    return float(val)


def _parse_opt_int(val: str | None) -> int | None:
    if val is None or val.strip() == "":
        return None
    return int(float(val))


def _parse_opt_bool(val: str | None) -> bool | None:
    if val is None or val.strip() == "":
        return None
    low = val.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return None


def result_to_csv_row(r: RunResult) -> dict:
    row = asdict(r)
    row["errors"] = "; ".join(r.errors)
    return row


def csv_row_to_result(row: dict[str, str]) -> RunResult:
    err_str = (row.get("errors") or "").strip()
    errors = [e.strip() for e in err_str.split(";") if e.strip()] if err_str else []
    check_ok = _parse_opt_bool(row.get("check_ok"))
    solu_ok = _parse_opt_bool(row.get("solu_ok"))
    return RunResult(
        instance=row["instance"],
        solver=row["solver"],
        status=row["status"],
        primal=_parse_opt_float(row.get("primal")),
        dual=_parse_opt_float(row.get("dual")),
        gap_pct=_parse_opt_float(row.get("gap_pct")),
        nodes=_parse_opt_int(row.get("nodes")),
        wall_time_s=float(row.get("wall_time_s") or 0.0),
        check_ok=True if check_ok is None else check_ok,
        solchecker_ok=_parse_opt_bool(row.get("solchecker_ok")),
        solu_ok=True if solu_ok is None else solu_ok,
        errors=errors,
        internal_time_s=_parse_opt_float(row.get("internal_time_s")),
        lp_iters=_parse_opt_int(row.get("lp_iters")),
        cuts_applied=_parse_opt_int(row.get("cuts_applied")),
        parse_s=_parse_opt_float(row.get("parse_s")),
        presolve_s=_parse_opt_float(row.get("presolve_s")),
        root_lp_s=_parse_opt_float(row.get("root_lp_s")),
        cuts_s=_parse_opt_float(row.get("cuts_s")),
        heuristics_s=_parse_opt_float(row.get("heuristics_s")),
        search_s=_parse_opt_float(row.get("search_s")),
        primal_dual_integral=_parse_opt_float(row.get("primal_dual_integral")),
        root_lp_bound=_parse_opt_float(row.get("root_lp_bound")),
        orig_rows=_parse_opt_int(row.get("orig_rows")),
        orig_cols=_parse_opt_int(row.get("orig_cols")),
        orig_nnz=_parse_opt_int(row.get("orig_nnz")),
        presolved_rows=_parse_opt_int(row.get("presolved_rows")),
        presolved_cols=_parse_opt_int(row.get("presolved_cols")),
        presolved_nnz=_parse_opt_int(row.get("presolved_nnz")),
        root_bound_after_cuts=_parse_opt_float(row.get("root_bound_after_cuts")),
        time_to_first_feasible_s=_parse_opt_float(row.get("time_to_first_feasible_s")),
        lp_refactorizations=_parse_opt_int(row.get("lp_refactorizations")),
        strong_branch_time_s=_parse_opt_float(row.get("strong_branch_time_s")),
        work_units=_parse_opt_int(row.get("work_units")),
        cpu_time_s=_parse_opt_float(row.get("cpu_time_s")),
        peak_rss_mb=_parse_opt_float(row.get("peak_rss_mb")),
        exit_code=_parse_opt_int(row.get("exit_code")),
        signal_name=(row.get("signal_name") or "").strip() or None,
        cpu_starved=bool(_parse_opt_bool(row.get("cpu_starved"))),
        sense=(row.get("sense") or "").strip().lower() or None,
        raw_json_path=(row.get("raw_json_path") or "").strip() or None,
        raw_trace_path=(row.get("raw_trace_path") or "").strip() or None,
    )


def load_resume_csv(path: Path) -> tuple[list[RunResult], set[tuple[str, str]]]:
    """Loads already-completed rows from an existing benchmark CSV for `--resume`."""
    results: list[RunResult] = []
    completed: set[tuple[str, str]] = set()
    if not path.exists() or path.stat().st_size == 0:
        return results, completed
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inst = (row.get("instance") or "").strip()
            sname = (row.get("solver") or "").strip()
            if not inst or not sname:
                continue
            key = (inst, sname)
            if key in completed:
                continue
            results.append(csv_row_to_result(row))
            completed.add(key)
    return results, completed


def write_results_csv_atomic(path: Path, results: list[RunResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(result_to_csv_row(r))
        f.flush()
    tmp.replace(path)


RESUME_GUARD_FIELDS = (
    "binary_sha256",
    "time_limit_s",
    "seed",
    "disable",
    "deterministic",
    "node_limit",
    "lp_iteration_limit",
    "work_limit",
    "orders",
)


def git_provenance(root: Path = ROOT) -> tuple[str, bool]:
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return rev, bool(status)


@functools.lru_cache(maxsize=1)
def _static_machine_provenance() -> dict[str, str | int | float | None]:
    cpu_model: str | None = None
    cpu_count_physical: int | None = None
    ram_gb: float | None = None

    if sys.platform == "darwin":
        try:
            p = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if p.returncode == 0 and p.stdout.strip():
                cpu_model = p.stdout.strip()
        except Exception:
            pass
        try:
            p = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if p.returncode == 0 and p.stdout.strip().isdigit():
                cpu_count_physical = int(p.stdout.strip())
        except Exception:
            pass
        try:
            p = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if p.returncode == 0 and p.stdout.strip().isdigit():
                ram_gb = round(int(p.stdout.strip()) / (1024.0**3), 2)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            try:
                text = cpuinfo.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"^\s*model name\s*:\s*(.+)$", text, re.MULTILINE)
                if m:
                    cpu_model = m.group(1).strip()
                cores: set[tuple[str, str]] = set()
                phys_id: str | None = None
                for line in text.splitlines():
                    if line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id") and phys_id is not None:
                        cores.add((phys_id, line.split(":", 1)[1].strip()))
                if cores:
                    cpu_count_physical = len(cores)
            except OSError:
                pass
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            try:
                text = meminfo.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"^\s*MemTotal\s*:\s*(\d+)\s*kB", text, re.MULTILINE)
                if m:
                    ram_gb = round(int(m.group(1)) / (1024.0**2), 2)
            except OSError:
                pass

    if not cpu_model:
        cpu_model = platform.processor() or platform.machine() or "unknown"
    if ram_gb is None:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                ram_gb = round((pages * page_size) / (1024.0**3), 2)
        except (ValueError, OSError, AttributeError):
            pass

    return {
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": cpu_count_physical,
        "ram_gb": ram_gb,
        "os_platform": platform.platform(),
        "kernel": platform.release(),
        "hostname": socket.gethostname(),
    }


def machine_provenance() -> dict[str, str | int | float | None]:
    info = dict(_static_machine_provenance())
    cloud = (os.environ.get("CLOUD_INSTANCE_TYPE") or "").strip()
    info["cloud_instance_type"] = cloud if cloud else None
    return info


def file_sha256(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_disable(disable: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if disable is None:
        return []
    if isinstance(disable, str):
        items = [c.strip() for c in disable.split(",") if c.strip()]
    else:
        items = [str(c).strip() for c in disable if str(c).strip()]
    return sorted(set(items))


def meta_path_for_csv(csv_path: Path) -> Path:
    return csv_path.with_suffix(".meta.json")


def build_run_metadata(
    *,
    solver_bin: Path | None,
    time_limit_s: float | None,
    seed: int | list[int] | None,
    jobs: int,
    threads: int = 1,
    run_id: str | None = None,
    raw_artifacts_dir: Path | str | None = None,
    cpu_starved_runs: int | None = None,
    node_limit: int | None = None,
    lp_iteration_limit: int | None = None,
    work_limit: int | None = None,
    disable: str | list[str] | tuple[str, ...] | None = None,
    deterministic: bool = False,
    baseline: str | None = None,
    extra: dict | None = None,
) -> dict:
    git_commit, git_dirty = git_provenance()
    art_str = (
        _display_path(raw_artifacts_dir)
        if isinstance(raw_artifacts_dir, Path)
        else raw_artifacts_dir
    )
    meta: dict = {
        "run_id": run_id,
        "raw_artifacts_dir": art_str,
        "binary_sha256": file_sha256(solver_bin),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "time_limit_s": time_limit_s,
        "seed": seed,
        "threads": threads,
        "jobs": jobs,
        "node_limit": node_limit,
        "lp_iteration_limit": lp_iteration_limit,
        "work_limit": work_limit,
        "disable": normalize_disable(disable),
        "deterministic": bool(deterministic),
        "baseline": baseline,
        "cpu_starved_runs": cpu_starved_runs,
    }
    meta.update(machine_provenance())
    if extra:
        meta.update(extra)
    return meta


def write_run_metadata_atomic(csv_path: Path, meta: dict) -> Path:
    mp = meta_path_for_csv(csv_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp.with_suffix(mp.suffix + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(mp)
    return mp


def check_resume_provenance(csv_path: Path, expected_meta: dict) -> list[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    mp = meta_path_for_csv(csv_path)
    if not mp.exists():
        return [f"missing provenance sidecar {mp.name} for existing CSV {csv_path.name}"]
    try:
        existing = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"corrupt provenance sidecar {mp.name}: {exc}"]
    if not isinstance(existing, dict):
        return [f"invalid provenance sidecar {mp.name}: expected JSON object"]

    mismatches: list[str] = []
    for field in RESUME_GUARD_FIELDS:
        old_val = existing.get(field)
        new_val = expected_meta.get(field)
        if field == "disable":
            old_cmp = normalize_disable(old_val)
            new_cmp = normalize_disable(new_val)
            if old_cmp != new_cmp:
                mismatches.append(f"{field}: existing={old_cmp!r} != current={new_cmp!r}")
        elif field == "deterministic":
            if bool(old_val) != bool(new_val):
                mismatches.append(f"{field}: existing={bool(old_val)!r} != current={bool(new_val)!r}")
        elif field == "time_limit_s" and isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
            if not math.isclose(float(old_val), float(new_val), rel_tol=1e-9, abs_tol=1e-9):
                mismatches.append(f"{field}: existing={old_val!r} != current={new_val!r}")
        elif field == "orders":
            old_ord = [0] if old_val is None else list(old_val)
            new_ord = [0] if new_val is None else list(new_val)
            if old_ord != new_ord:
                mismatches.append(f"{field}: existing={old_ord!r} != current={new_ord!r}")
        elif old_val != new_val:
            mismatches.append(f"{field}: existing={old_val!r} != current={new_val!r}")
    return mismatches


def shifted_geom_mean(values: list[float], shift: float = 10.0) -> float:
    if not values:
        return 0.0
    mean_log = sum(math.log(max(0.0, v) + shift) for v in values) / len(values)
    return math.exp(mean_log) - shift


def solver_version(name: str, *, solver_bin: Path | None = None) -> str:
    try:
        if is_rust_solver_name(name):
            bin_path = solver_bin if solver_bin is not None else RUST_SOLVER_BIN
            p = subprocess.run([str(bin_path), "--version"], capture_output=True, text=True, timeout=5, check=False)
            return (p.stdout or p.stderr).strip()
        if name == "highs":
            if shutil.which("highs") is not None:
                p = subprocess.run(["highs", "--version"], capture_output=True, text=True, timeout=5, check=False)
                m = re.search(r"HiGHS version\s+([\d.]+)", p.stdout + p.stderr)
                return f"HiGHS {m.group(1)}" if m else "HiGHS"
            import highspy  # type: ignore[import-not-found]

            return f"HiGHS {highspy.HIGHS_VERSION_MAJOR}.{highspy.HIGHS_VERSION_MINOR}.{highspy.HIGHS_VERSION_PATCH}"
        if name == "scip":
            p = subprocess.run(["scip", "--version"], capture_output=True, text=True, timeout=5, check=False)
            m = re.search(r"SCIP version\s+([\d.]+)", p.stdout + p.stderr)
            return f"SCIP {m.group(1)}" if m else "SCIP"
        if name == "cbc":
            p = subprocess.run(["cbc"], input="quit\n", capture_output=True, text=True, timeout=3, check=False)
            m = re.search(r"Version:\s*([\d.]+)", p.stdout + p.stderr)
            return f"CBC {m.group(1)}" if m else "CBC"
        if name == "popso":
            exe = find_popso_bin() or "popso"
            p = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5, check=False)
            out = (p.stdout or p.stderr).strip()
            return out.splitlines()[0] if out else "popso"
    except Exception:
        pass
    return name


def _is_failed_result(r: RunResult) -> bool:
    return (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or bool(r.errors)


def _format_failure_line(r: RunResult, peers_by_inst: dict[str, list[RunResult]]) -> str:
    peers = peers_by_inst.get(r.instance, [])
    rows = r.orig_rows
    cols = r.orig_cols
    nnz = r.orig_nnz
    if rows is None or cols is None:
        for p in peers:
            if p.orig_rows is not None and p.orig_cols is not None:
                rows, cols, nnz = p.orig_rows, p.orig_cols, p.orig_nnz
                break
    ctx_parts: list[str] = []
    if rows is not None and cols is not None:
        dim_s = f"matrix={rows}x{cols}"
        if nnz is not None:
            dim_s += f" (nnz={nnz})"
        ctx_parts.append(dim_s)
    other_statuses = [
        f"{p.solver}={p.status}"
        for p in peers
        if p.solver != r.solver and p.status != r.status
    ]
    if other_statuses:
        ctx_parts.append(f"status={r.status} vs {', '.join(other_statuses)}")
    ctx_suffix = f" [{' | '.join(ctx_parts)}]" if ctx_parts else ""
    err_text = "; ".join(r.errors) if r.errors else f"status={r.status}"
    return f"  - [{r.solver}] {r.instance}: {err_text}{ctx_suffix}"


def run_benchmark(
    tier: int,
    solvers: list[str],
    time_limit: float,
    jobs: int,
    seed: int,
    check_repeatability: bool,
    resume_csv: Path | None = None,
    out_csv: Path | None = None,
    rival_gap: float | None = None,
    solver_bin: Path | None = None,
    force_resume: bool = False,
    allow_missing_solchecker: bool = False,
    fuzz_count: int = DEFAULT_TIER0_FUZZ_COUNT,
    fuzz_seed: int | str = DEFAULT_TIER0_FUZZ_SEED,
    fuzz_only: bool = False,
    keep_raw_artifacts: bool = True,
) -> int:
    solchecker_enabled = SOLCHECKER_BIN.exists()
    if not solchecker_enabled and not allow_missing_solchecker:
        print(
            f"error: MIPLIB solchecker not found at {SOLCHECKER_BIN}. "
            "Run `just build-solchecker` (or `python3 benchmarks/bench.py build-solchecker`), "
            "or pass `--allow-missing-solchecker` to bypass GMP verification.",
            file=sys.stderr,
        )
        return 2

    if fuzz_count < 0:
        print(f"error: --fuzz-count must be >= 0 (got {fuzz_count})", file=sys.stderr)
        return 2
    if fuzz_only and tier != 0:
        print("error: --fuzz-only is only valid with --tier 0", file=sys.stderr)
        return 2
    try:
        resolved_fuzz_seed = resolve_tier0_fuzz_seed(fuzz_seed) if tier == 0 else None
    except ValueError as exc:
        print(f"error: invalid --fuzz-seed {fuzz_seed!r}: {exc}", file=sys.stderr)
        return 2

    out_dir = BENCH_DIR / "results" / "latest"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if out_csv is not None:
        csv_out = out_csv
    elif resume_csv is not None:
        csv_out = resume_csv
    else:
        csv_out = out_dir / f"tier{tier}_{ts}.csv"
    run_id = csv_out.stem
    raw_artifacts_dir = (csv_out.parent / f"{run_id}_artifacts") if keep_raw_artifacts else None

    effective_solver_bin = solver_bin if solver_bin is not None else RUST_SOLVER_BIN
    extra_meta: dict = {
        "tool": "bench",
        "tier": tier,
        "solvers": list(solvers),
        "rival_gap": rival_gap,
        "solchecker_enabled": solchecker_enabled,
    }
    if tier == 0:
        extra_meta["fuzz_count"] = fuzz_count
        extra_meta["fuzz_seed"] = resolved_fuzz_seed
        extra_meta["fuzz_only"] = bool(fuzz_only)
    run_meta = build_run_metadata(
        solver_bin=effective_solver_bin,
        time_limit_s=time_limit,
        seed=seed,
        jobs=jobs,
        threads=1,
        run_id=run_id,
        raw_artifacts_dir=raw_artifacts_dir,
        cpu_starved_runs=0,
        node_limit=None,
        lp_iteration_limit=None,
        disable=None,
        deterministic=False,
        baseline=None,
        extra=extra_meta,
    )

    if resume_csv is not None and resume_csv.exists() and resume_csv.stat().st_size > 0:
        mismatches = check_resume_provenance(resume_csv, run_meta)
        if mismatches:
            detail = "; ".join(mismatches)
            if not force_resume:
                print(
                    f"error: refusing to resume {resume_csv} due to provenance mismatch ({detail}). "
                    "Pass `--force-resume` to override.",
                    file=sys.stderr,
                )
                return 2
            print(
                f"warning: forcing resume of {resume_csv} despite provenance mismatch ({detail})",
                file=sys.stderr,
            )

    solu_map = parse_solu(SOLU_FILE)
    if tier == 0 and TIER0_SOLU_FILE.exists():
        solu_map.update(parse_solu(TIER0_SOLU_FILE))

    if tier == 0:
        assert resolved_fuzz_seed is not None
        fuzz_base = BENCH_DIR / "cache" / "tier0_fuzz"
        fuzz_dir = tier0_fuzz_dir(fuzz_base, count=fuzz_count, seed=resolved_fuzz_seed)
        fuzzed = generate_tier0_random_milps(fuzz_dir, count=fuzz_count, seed=resolved_fuzz_seed)
        if fuzz_only:
            instances = fuzzed
        else:
            fixtures = sorted(FIXTURE_DIR.glob("*.mps"))
            regressions = sorted(REGRESSION_DIR.glob("*.mps")) if REGRESSION_DIR.exists() else []
            instances = fixtures + regressions + fuzzed
    else:
        instances = fetch_tier(tier, jobs=max(2, jobs))

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    json_out = csv_out.with_suffix(".json")

    all_results: list[RunResult] = []
    completed_keys: set[tuple[str, str]] = set()
    if resume_csv is not None:
        if resume_csv.exists():
            all_results, completed_keys = load_resume_csv(resume_csv)
            print(f"Resuming from {resume_csv} ({len(completed_keys)} completed (instance, solver) rows)")
            write_results_csv_atomic(csv_out, all_results)
        else:
            print(f"Resume file {resume_csv} does not exist yet; starting fresh -> {csv_out}")
            write_results_csv_atomic(csv_out, [])
    else:
        write_results_csv_atomic(csv_out, [])
    write_run_metadata_atomic(csv_out, run_meta)

    fuzz_info = (
        f" | fuzz_seed={resolved_fuzz_seed} fuzz_count={fuzz_count}"
        f"{' (fuzz-only)' if fuzz_only else ''}"
        if tier == 0
        else ""
    )
    print(
        f"Running Tier {tier} ({len(instances)} instances) | solvers={','.join(solvers)} | "
        f"limit={time_limit}s | jobs={jobs} | solchecker={'ON' if solchecker_enabled else 'OFF'}"
        f"{fuzz_info} | out={_display_path(csv_out)}"
    )

    # Run solver-by-solver so Tier 0 can optionally derive reference .solu from HiGHS for synthetic fixtures.
    ordered_solvers = (["highs"] + [s for s in solvers if s != "highs"]) if "highs" in solvers else solvers
    tier0_ref: dict[str, SoluEntry] = dict(solu_map)

    if tier == 0:
        for r in all_results:
            if r.solver == "highs" and r.instance not in tier0_ref and r.check_ok and (r.solchecker_ok in (None, True)):
                if r.status == "OPTIMAL" and r.primal is not None:
                    tier0_ref[r.instance] = SoluEntry("opt", r.primal)
                elif r.status == "INFEASIBLE":
                    tier0_ref[r.instance] = SoluEntry("inf", None)

    with csv_out.open("a", newline="", encoding="utf-8") as csv_fp:
        csv_writer = csv.DictWriter(csv_fp, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        for sname in ordered_solvers:
            if sname == "highs":
                if not highs_available():
                    print("SKIP highs: binary and highspy not found")
                    continue
            elif sname == "popso":
                if find_popso_bin() is None:
                    print("SKIP popso: binary not found on PATH or .venv/bin")
                    continue
            elif not is_rust_solver_name(sname) and shutil.which(sname) is None:
                print(f"SKIP {sname}: binary not found on PATH")
                continue

            pending = [mps for mps in instances if (instance_name(mps), sname) not in completed_keys]
            skipped = len(instances) - len(pending)
            if skipped > 0:
                print(f"  [{sname}] skipping {skipped}/{len(instances)} already-completed instances")

            s_results: list[RunResult] = []
            if pending:
                extra_eval_kwargs: dict = {}
                if rival_gap is not None:
                    extra_eval_kwargs["rival_gap"] = rival_gap
                if solver_bin is not None:
                    extra_eval_kwargs["solver_bin"] = solver_bin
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
                            artifacts_dir=raw_artifacts_dir,
                            **extra_eval_kwargs,
                        )
                        for mps in pending
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        r = fut.result()
                        s_results.append(r)
                        all_results.append(r)
                        completed_keys.add((r.instance, r.solver))
                        csv_writer.writerow(result_to_csv_row(r))
                        csv_fp.flush()

            # On Tier 0 synthetic problems, populate ground-truth oracle from verified HiGHS optimal/infeasible runs.
            if tier == 0 and sname == "highs":
                for r in s_results:
                    if r.instance not in tier0_ref and r.check_ok and (r.solchecker_ok in (None, True)):
                        if r.status == "OPTIMAL" and r.primal is not None:
                            tier0_ref[r.instance] = SoluEntry("opt", r.primal)
                        elif r.status == "INFEASIBLE":
                            tier0_ref[r.instance] = SoluEntry("inf", None)

    err_counts_before = [len(r.errors) for r in all_results]
    check_cross_solver_consistency(all_results)
    if [len(r.errors) for r in all_results] != err_counts_before:
        write_results_csv_atomic(csv_out, all_results)

    run_meta["cpu_starved_runs"] = sum(1 for r in all_results if r.cpu_starved)
    write_run_metadata_atomic(csv_out, run_meta)

    json_out.write_text(json.dumps([asdict(r) for r in all_results], indent=2))

    # Print Mittelmann summary table
    print("\n| Solver | Version | Run | Solved | Failures | SGM Time (10s) | Mean Unsolved Gap |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    total_failures = 0
    solver_failures = 0
    for sname in solvers:
        rows = [r for r in all_results if r.solver == sname]
        if not rows:
            continue
        def is_failed(r: RunResult) -> bool:
            return (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or bool(r.errors)

        def is_verified_solved(r: RunResult) -> bool:
            return (not is_failed(r)) and r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")

        solved = sum(1 for r in rows if is_verified_solved(r))
        failures = sum(1 for r in rows if is_failed(r))
        total_failures += failures
        if is_rust_solver_name(sname):
            solver_failures += failures
        times = [
            min(r.wall_time_s, time_limit) if is_verified_solved(r) else time_limit
            for r in rows
        ]
        sgm = shifted_geom_mean(times, shift=10.0)
        unsolved_gaps = [r.gap_pct for r in rows if not is_verified_solved(r) and r.gap_pct is not None]
        gap_str = f"{sum(unsolved_gaps)/len(unsolved_gaps):.2f}%" if unsolved_gaps else "—"
        ver = solver_version(sname, solver_bin=solver_bin) if solver_bin is not None else solver_version(sname)
        print(
            f"| {sname} | {ver} | {len(rows)} | {solved}/{len(rows)} | {failures} | {sgm:.3f}s | {gap_str} |"
        )

    exit_code = 0
    if total_failures > 0:
        peers_by_inst: dict[str, list[RunResult]] = {}
        for r in all_results:
            peers_by_inst.setdefault(r.instance, []).append(r)

        failed_rows = [r for r in all_results if _is_failed_result(r)]
        if any(is_rust_solver_name(s) for s in solvers):
            cand_failed = [r for r in failed_rows if is_rust_solver_name(r.solver)]
            rival_failed = [r for r in failed_rows if not is_rust_solver_name(r.solver)]
            if cand_failed:
                print("\nCANDIDATE FAILURES:")
                for r in cand_failed:
                    print(_format_failure_line(r, peers_by_inst))
            if rival_failed:
                print("\nRIVAL FAILURES (informational):")
                for r in rival_failed:
                    print(_format_failure_line(r, peers_by_inst))
            if solver_failures > 0:
                exit_code = 1
        else:
            print("\nCANDIDATE FAILURES:")
            for r in failed_rows:
                print(_format_failure_line(r, peers_by_inst))
            exit_code = 1

    print(f"\nSaved detailed results -> {_display_path(csv_out)}")

    ledger_path = BENCH_DIR / "results" / "experiments.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as lf:
        for sname in solvers:
            srows = [r for r in all_results if r.solver == sname]
            if not srows:
                continue
            ok_solved = sum(
                1
                for r in srows
                if r.check_ok
                and (r.solchecker_ok is not False)
                and r.solu_ok
                and not r.errors
                and r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")
            )
            fails = sum(
                1
                for r in srows
                if (not r.check_ok) or (r.solchecker_ok is False) or (not r.solu_ok) or bool(r.errors)
            )
            times = [
                min(r.wall_time_s, time_limit)
                if r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") and r.check_ok and r.solu_ok
                else time_limit
                for r in srows
            ]
            gaps = [
                r.gap_pct
                for r in srows
                if r.status not in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED") and r.gap_pct is not None
            ]
            pdis = [r.primal_dual_integral for r in srows if r.primal_dual_integral is not None]
            ver = solver_version(sname, solver_bin=solver_bin) if solver_bin is not None else solver_version(sname)
            starved_cnt = sum(1 for r in srows if r.cpu_starved)
            entry = {
                "timestamp": ts,
                "run_id": run_id,
                "raw_artifacts_dir": run_meta["raw_artifacts_dir"],
                "tool": "bench",
                "exit_code": exit_code,
                "git_commit": run_meta["git_commit"],
                "git_dirty": run_meta["git_dirty"],
                "binary_sha256": run_meta["binary_sha256"] if is_rust_solver_name(sname) else None,
                "tier": tier,
                "solver": sname,
                "version": ver,
                "time_limit_s": time_limit,
                "seed": seed,
                "threads": 1,
                "jobs": jobs,
                "disable": [],
                "node_limit": None,
                "lp_iteration_limit": None,
                "solchecker_enabled": solchecker_enabled,
                "instances": len(srows),
                "solved": ok_solved,
                "failures": fails,
                "cpu_starved_runs": starved_cnt,
                "sgm_time_s": round(shifted_geom_mean(times, shift=10.0), 4),
                "mean_unsolved_gap_pct": round(sum(gaps) / len(gaps), 3) if gaps else None,
                "mean_pdi": round(sum(pdis) / len(pdis), 4) if pdis else None,
                "rival_gap": rival_gap,
                "csv": _display_path(csv_out),
            }
            for k in (
                "cpu_model",
                "cpu_count_logical",
                "cpu_count_physical",
                "ram_gb",
                "os_platform",
                "kernel",
                "hostname",
                "cloud_instance_type",
            ):
                entry[k] = run_meta.get(k)
            lf.write(json.dumps(entry) + "\n")
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="MIPLIB 2017 benchmark & verification harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build-solchecker", help="Download and compile official MIPLIB 2017 solchecker")

    p_fetch = sub.add_parser("fetch", help="Download and cache instances for a tier")
    p_fetch.add_argument("--tier", type=int, choices=[1, 2, 3], required=True)
    p_fetch.add_argument("--jobs", type=int, default=4)

    p_run = sub.add_parser("run", help="Run solvers and verify every answer")
    p_run.add_argument("--tier", type=int, choices=[0, 1, 2, 3], required=True)
    p_run.add_argument("--solvers", type=str, default="edt-solver,cbc,scip,highs")
    p_run.add_argument("--time-limit", type=float, default=15.0)
    p_run.add_argument("--jobs", type=int, default=2)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--check-repeatability", action="store_true")
    p_run.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an interrupted run from an existing CSV, skipping completed (instance, solver) rows.",
    )
    p_run.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output CSV path (defaults to --resume path or benchmarks/results/latest/tier<T>_<ts>.csv).",
    )
    p_run.add_argument(
        "--rival-gap",
        type=float,
        default=None,
        help="Optional relative optimality gap passed to HiGHS (mip_rel_gap) and SCIP (limits/gap) for matched-tolerance evaluation.",
    )
    p_run.add_argument(
        "--solver-bin",
        type=Path,
        default=None,
        help="Optional path to the Rust `edt-solver` binary (defaults to $SOLVER_BIN or target/release/edt-solver).",
    )
    p_run.add_argument(
        "--force-resume",
        action="store_true",
        help="Allow resuming an existing CSV even if its provenance sidecar is missing or mismatched.",
    )
    p_run.add_argument(
        "--allow-missing-solchecker",
        action="store_true",
        help="Allow running even when the MIPLIB C++ solchecker binary is not installed.",
    )
    p_run.add_argument(
        "--fuzz-count",
        type=int,
        default=DEFAULT_TIER0_FUZZ_COUNT,
        help="Number of random MILPs to generate for Tier 0 fuzzing (default 16).",
    )
    p_run.add_argument(
        "--fuzz-seed",
        type=str,
        default=str(DEFAULT_TIER0_FUZZ_SEED),
        help="RNG seed for Tier 0 random MILPs: integer or 'random' (default 2026).",
    )
    p_run.add_argument(
        "--fuzz-only",
        action="store_true",
        help="With --tier 0, run only generated fuzz MILPs and skip static fixtures and regressions.",
    )
    p_run.add_argument(
        "--no-raw-artifacts",
        action="store_true",
        help="Do not retain per-solve raw JSON/trace artifacts alongside the benchmark CSV.",
    )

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
            resume_csv=args.resume,
            out_csv=args.out,
            rival_gap=args.rival_gap,
            solver_bin=args.solver_bin,
            force_resume=args.force_resume,
            allow_missing_solchecker=args.allow_missing_solchecker,
            fuzz_count=args.fuzz_count,
            fuzz_seed=args.fuzz_seed,
            fuzz_only=args.fuzz_only,
            keep_raw_artifacts=not args.no_raw_artifacts,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
