#!/usr/bin/env python3
"""Modal cloud benchmark runner for `edt-solver`, HiGHS, and SCIP.

Supports:
  - One-time idempotent MIPLIB `.mps.gz` upload to a Modal Volume
  - Cached Linux x86_64 release builds of `edt-solver` on a persistent Cargo Volume
  - Parallel single-threaded co-located multi-solver sweeps (all solvers for one
    instance run on the same physical container CPU, with per-solver atomic checkpoints)
  - Parallel same-container interleaved Stage 2 A/B gates
  - Permanent local download of CSV, metadata, JSON summary, and raw `.json`/`.trace.jsonl`
    telemetry artifacts into `benchmarks/results/latest/`

Usage (from repo root using the venv with `modal` installed):
  .venv/bin/modal run benchmarks/modal_run.py --mode smoke --time-limit 20
  .venv/bin/modal run benchmarks/modal_run.py --mode sweep --tier 2 --solvers edt-solver,highs,scip --time-limit 300
  .venv/bin/modal run benchmarks/modal_run.py --mode download --run-id <run_id>
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    import bench  # noqa: E402
except ImportError:
    bench = None  # type: ignore[assignment]

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

SOLCHECKER_ZIP_URL = "https://miplib.zib.de/downloads/miplib2017-testscript-v1.0.4.zip"

APP_NAME = "edt-solver-bench"
CACHE_VOL_NAME = "edt-solver-miplib-cache"
CARGO_VOL_NAME = "edt-solver-cargo-cache"
RESULTS_VOL_NAME = "edt-solver-results"

REMOTE_CACHE_MOUNT = "/cache"
REMOTE_CARGO_MOUNT = "/cargo-cache"
REMOTE_RESULTS_MOUNT = "/results"
REMOTE_APP_DIR = "/app"
REMOTE_SOLCHECKER_BIN = "/usr/local/bin/solchecker"

DEFAULT_SOLVERS = ("edt-solver", "highs", "scip")
DEFAULT_SMOKE_INSTANCES = (
    "50v-10.mps.gz",
    "air05.mps.gz",
    "assign1-5-8.mps.gz",
    "binkar10_1.mps.gz",
    "gen-ip054.mps.gz",
)

NAMED_PANELS: dict[str, tuple[str, ...]] = {
    "smoke": DEFAULT_SMOKE_INSTANCES,
    "dev24": (
        "neos-911970.mps.gz",
        "dano3_3.mps.gz",
        "dano3_5.mps.gz",
        "tbfp-network.mps.gz",
        "cod105.mps.gz",
        "graph20-20-1rand.mps.gz",
        "neos-2978193-inde.mps.gz",
        "neos5.mps.gz",
        "fast0507.mps.gz",
        "fiball.mps.gz",
        "neos-1171448.mps.gz",
        "neos-960392.mps.gz",
        "gen-ip002.mps.gz",
        "h80x6320d.mps.gz",
        "lotsize.mps.gz",
        "50v-10.mps.gz",
        "glass4.mps.gz",
        "gen-ip054.mps.gz",
        "pk1.mps.gz",
        "beasleyC3.mps.gz",
        "air05.mps.gz",
        "cbs-cta.mps.gz",
        "eil33-2.mps.gz",
        "markshare_4_0.mps.gz",
    ),
    "stage3_36": (
        # dev24 core panel
        "neos-911970.mps.gz",
        "dano3_3.mps.gz",
        "dano3_5.mps.gz",
        "tbfp-network.mps.gz",
        "cod105.mps.gz",
        "graph20-20-1rand.mps.gz",
        "neos-2978193-inde.mps.gz",
        "neos5.mps.gz",
        "fast0507.mps.gz",
        "fiball.mps.gz",
        "neos-1171448.mps.gz",
        "neos-960392.mps.gz",
        "gen-ip002.mps.gz",
        "h80x6320d.mps.gz",
        "lotsize.mps.gz",
        "50v-10.mps.gz",
        "glass4.mps.gz",
        "gen-ip054.mps.gz",
        "pk1.mps.gz",
        "beasleyC3.mps.gz",
        "air05.mps.gz",
        "cbs-cta.mps.gz",
        "eil33-2.mps.gz",
        "markshare_4_0.mps.gz",
        # 12 root-cut & easy-model guards from tier2_300s_followup
        "pg.mps.gz",
        "mc11.mps.gz",
        "irp.mps.gz",
        "app1-1.mps.gz",
        "neos-1445765.mps.gz",
        "drayage-100-23.mps.gz",
        "neos-3004026-krka.mps.gz",
        "neos-4647030-tutaki.mps.gz",
        "neos-787933.mps.gz",
        "nursesched-sprint02.mps.gz",
        "nw04.mps.gz",
        "uccase12.mps.gz",
    ),
}

def _load_anchor60_panel(root: Path = ROOT) -> tuple[str, ...]:
    order_path = root / "benchmarks" / "studies" / "tier2_stratified_order.json"
    if not order_path.exists():
        return ()
    try:
        data = json.loads(order_path.read_text(encoding="utf-8"))
        names = data.get("anchor_60") or []
        return tuple(
            n if n.endswith(".mps.gz") or n.endswith(".mps") else f"{n}.mps.gz"
            for n in names
            if isinstance(n, str) and n.strip()
        )
    except (OSError, json.JSONDecodeError):
        return ()


if _load_anchor60_panel():
    NAMED_PANELS["anchor_60"] = _load_anchor60_panel()


SOURCE_INCLUDE_FILES = ("Cargo.toml", "Cargo.lock")
SOURCE_INCLUDE_DIRS = ("crates",)


def iter_rust_source_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    for rel in SOURCE_INCLUDE_FILES:
        p = root / rel
        if p.exists() and p.is_file():
            files.append(p)
    for rel_dir in SOURCE_INCLUDE_DIRS:
        base = root / rel_dir
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in ("target", ".git", "__pycache__") for part in p.parts):
                continue
            files.append(p)
    return sorted(set(files))


def compute_source_hash(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for path in iter_rust_source_files(root):
        rel = path.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_build_key(root: Path = ROOT) -> str:
    git_sha, _ = bench.git_provenance(root)
    short_sha = (git_sha or "nogit")[:12]
    src_hash = compute_source_hash(root)[:12]
    return f"{short_sha}-{src_hash}"


def pack_rust_source_tarball(root: Path = ROOT) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            for path in iter_rust_source_files(root):
                rel = path.relative_to(root).as_posix()
                data = path.read_bytes()
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def resolve_instance_filenames(
    *,
    tier: int,
    instances_arg: str = "",
    panel: str = "",
    max_instances: int = 0,
    root: Path = ROOT,
) -> list[str]:
    if instances_arg.strip():
        raw = [tok.strip() for tok in instances_arg.split(",") if tok.strip()]
        names = [tok if tok.endswith(".mps.gz") or tok.endswith(".mps") else f"{tok}.mps.gz" for tok in raw]
    elif panel.strip():
        key = panel.strip()
        if key not in NAMED_PANELS:
            raise ValueError(f"Unknown panel '{key}'; available: {sorted(NAMED_PANELS)}")
        names = list(NAMED_PANELS[key])
    else:
        manifest = root / "benchmarks" / "manifests" / bench.TIER_MANIFESTS[tier].name
        if not manifest.exists():
            raise RuntimeError(f"Manifest not found: {manifest}")
        names = [
            line.strip()
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
    if max_instances > 0:
        names = names[:max_instances]
    return names


def parse_solver_list(raw: str) -> list[str]:
    solvers = [s.strip() for s in raw.split(",") if s.strip()]
    if not solvers:
        raise ValueError("Solver list must not be empty")
    allowed = {"edt-solver", "highs", "scip", "popso"}
    unknown = [s for s in solvers if s not in allowed]
    if unknown:
        raise ValueError(f"Unsupported Modal solvers: {unknown}; supported: {sorted(allowed)}")
    return solvers


def parse_arms_enable(raw: str) -> list[dict[str, str]]:
    arms: list[dict[str, str]] = []
    seen: set[str] = set()
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --arms-enable entry '{tok}'; expected label=comp1+comp2")
        label, spec = tok.split("=", 1)
        label = label.strip()
        if not label or label in seen:
            raise ValueError(f"Invalid or duplicate arm label '{label}'")
        seen.add(label)
        enable_parts: list[str] = []
        disable_parts: list[str] = []
        for raw_part in spec.split("+"):
            part = raw_part.strip()
            if not part:
                continue
            if part.startswith("-"):
                disable_parts.append(part[1:].strip())
            else:
                enable_parts.append(part)
        arms.append(
            {
                "label": label,
                "enable": ",".join(enable_parts),
                "disable": ",".join(disable_parts),
            }
        )
    if not arms:
        raise ValueError("--arms-enable must define at least one arm")
    return arms


def make_run_id(tier: int, time_limit: float, mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tl_tag = f"{int(time_limit)}s" if float(time_limit).is_integer() else f"{time_limit:g}s"
    prefix = "modal_smoke" if mode == "smoke" else f"modal_tier{tier}"
    return f"{prefix}_{tl_tag}_{stamp}"


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{random.randint(1000, 9999)}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_cpu_model_linux() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                val = line.split(":", 1)[1].strip()
                if val:
                    return val
    except OSError:
        pass
    try:
        proc = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=3, check=False)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.lower().startswith("model name:"):
                    val = line.split(":", 1)[1].strip()
                    if val and val != "-":
                        return val
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def remap_artifact_path(
    remote_path: str | None,
    *,
    run_id: str,
    local_artifacts_dir: Path,
    root: Path = ROOT,
) -> str | None:
    if not remote_path:
        return None
    marker = f"/results/{run_id}/artifacts/"
    if marker in remote_path:
        rel_sub = remote_path.split(marker, 1)[1].lstrip("/")
    else:
        rel_sub = Path(remote_path).name
    local_path = local_artifacts_dir / rel_sub
    if not local_path.exists():
        return None
    try:
        return str(local_path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(local_path)


def result_dict_to_run_result(
    raw: dict[str, Any],
    *,
    run_id: str,
    local_artifacts_dir: Path,
    root: Path = ROOT,
) -> bench.RunResult:
    errors = raw.get("errors") or []
    if isinstance(errors, str):
        errors = [e.strip() for e in errors.split(";") if e.strip()]
    return bench.RunResult(
        instance=str(raw["instance"]),
        solver=str(raw["solver"]),
        status=str(raw["status"]),
        primal=raw.get("primal"),
        dual=raw.get("dual"),
        gap_pct=raw.get("gap_pct"),
        nodes=raw.get("nodes"),
        wall_time_s=float(raw["wall_time_s"]),
        check_ok=bool(raw["check_ok"]),
        solchecker_ok=raw.get("solchecker_ok"),
        solu_ok=bool(raw["solu_ok"]),
        errors=list(errors),
        internal_time_s=raw.get("internal_time_s"),
        lp_iters=raw.get("lp_iters"),
        cuts_applied=raw.get("cuts_applied"),
        parse_s=raw.get("parse_s"),
        presolve_s=raw.get("presolve_s"),
        root_lp_s=raw.get("root_lp_s"),
        cuts_s=raw.get("cuts_s"),
        heuristics_s=raw.get("heuristics_s"),
        search_s=raw.get("search_s"),
        primal_dual_integral=raw.get("primal_dual_integral"),
        root_lp_bound=raw.get("root_lp_bound"),
        orig_rows=raw.get("orig_rows"),
        orig_cols=raw.get("orig_cols"),
        orig_nnz=raw.get("orig_nnz"),
        presolved_rows=raw.get("presolved_rows"),
        presolved_cols=raw.get("presolved_cols"),
        presolved_nnz=raw.get("presolved_nnz"),
        root_bound_after_cuts=raw.get("root_bound_after_cuts"),
        time_to_first_feasible_s=raw.get("time_to_first_feasible_s"),
        lp_refactorizations=raw.get("lp_refactorizations"),
        strong_branch_time_s=raw.get("strong_branch_time_s"),
        work_units=raw.get("work_units"),
        cpu_time_s=raw.get("cpu_time_s"),
        peak_rss_mb=raw.get("peak_rss_mb"),
        exit_code=raw.get("exit_code"),
        signal_name=raw.get("signal_name"),
        cpu_starved=bool(raw.get("cpu_starved", False)),
        sense=raw.get("sense"),
        raw_json_path=remap_artifact_path(
            raw.get("raw_json_path"),
            run_id=run_id,
            local_artifacts_dir=local_artifacts_dir,
            root=root,
        ),
        raw_trace_path=remap_artifact_path(
            raw.get("raw_trace_path"),
            run_id=run_id,
            local_artifacts_dir=local_artifacts_dir,
            root=root,
        ),
    )


def summarize_results_by_solver(
    results: list[bench.RunResult],
    solvers: list[str],
    time_limit: float,
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for solver in solvers:
        rows = [r for r in results if r.solver == solver]
        solved = [
            r
            for r in rows
            if r.status in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")
            and r.check_ok
            and r.solu_ok
            and r.solchecker_ok is not False
        ]
        failures = [r for r in rows if (not r.check_ok) or (not r.solu_ok) or (r.solchecker_ok is False)]
        unsolved = [r for r in rows if r not in solved]
        unsolved_gaps = [r.gap_pct for r in unsolved if r.gap_pct is not None]
        times = [
            min(r.wall_time_s, time_limit) if r in solved else time_limit
            for r in rows
        ]
        sgm = bench.shifted_geom_mean(times, shift=10.0) if times else float("nan")
        feasible = [r for r in rows if r.primal is not None or r.status == "INFEASIBLE"]
        starved = [r for r in rows if r.cpu_starved]
        killed = [r for r in rows if r.status in ("KILLED", "TIMEOUT", "ERROR")]
        summary[solver] = {
            "total": len(rows),
            "solved": len(solved),
            "failures": len(failures),
            "feasible": len(feasible),
            "sgm_time_s": round(sgm, 4) if times else None,
            "mean_unsolved_gap_pct": (
                round(sum(unsolved_gaps) / len(unsolved_gaps), 4) if unsolved_gaps else None
            ),
            "unsolved_with_gap": len(unsolved_gaps),
            "cpu_starved": len(starved),
            "killed_or_timeout": len(killed),
        }
    return summary


def assemble_local_bundle(
    *,
    run_id: str,
    raw_dir: Path,
    artifacts_dir: Path,
    output_dir: Path,
    expected_instances: list[str] | None = None,
    expected_solvers: list[str] | None = None,
    time_limit: float = 300.0,
    seed: int = 42,
    tier: int = 2,
    build_info: dict[str, Any] | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    result_files = sorted(raw_dir.rglob("*.result.json"))
    results: list[bench.RunResult] = []
    solver_versions: dict[str, str] = {}
    cpu_models: dict[str, int] = {}

    for rf in result_files:
        payload = json.loads(rf.read_text(encoding="utf-8"))
        res_dict = payload["result"]
        host_meta = payload.get("host") or {}
        if host_meta.get("solver_version"):
            solver_versions[res_dict["solver"]] = str(host_meta["solver_version"])
        cpu = str(host_meta.get("cpu_model") or "unknown")
        cpu_models[cpu] = cpu_models.get(cpu, 0) + 1
        results.append(
            result_dict_to_run_result(
                res_dict,
                run_id=run_id,
                local_artifacts_dir=artifacts_dir,
                root=root,
            )
        )

    results.sort(key=lambda r: (r.instance, r.solver))
    bench.check_cross_solver_consistency(results)

    solvers_seen = expected_solvers or sorted({r.solver for r in results})
    missing_pairs: list[tuple[str, str]] = []
    if expected_instances:
        present = {(r.instance, r.solver) for r in results}
        for fname in expected_instances:
            inst = bench.instance_name(Path(fname))
            for solver in solvers_seen:
                if (inst, solver) not in present:
                    missing_pairs.append((inst, solver))

    csv_path = output_dir / f"{run_id}.csv"
    bench.write_results_csv_atomic(csv_path, results)

    summary = summarize_results_by_solver(results, solvers_seen, time_limit)
    git_sha, git_dirty = bench.git_provenance(root)
    meta = {
        "run_id": run_id,
        "runner": "modal",
        "tier": tier,
        "solvers": solvers_seen,
        "solver_versions": solver_versions,
        "time_limit_s": time_limit,
        "seed": seed,
        "threads": 1,
        "memory_mb": 8192,
        "cpu_cores": 1.0,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "build_info": build_info or {},
        "modal_cpu_models": cpu_models,
        "assembled_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_results": len(results),
        "missing_pairs": len(missing_pairs),
        "artifacts_dir": str(artifacts_dir.resolve().relative_to(root.resolve()))
        if artifacts_dir.resolve().is_relative_to(root.resolve())
        else str(artifacts_dir),
    }
    meta_path = bench.write_run_metadata_atomic(csv_path, meta)

    json_path = output_dir / f"{run_id}.json"
    atomic_write_json(
        json_path,
        {
            "meta": meta,
            "summary": summary,
            "missing_pairs": missing_pairs,
            "results": [asdict(r) for r in results],
        },
    )

    return {
        "csv_path": str(csv_path),
        "meta_path": str(meta_path),
        "json_path": str(json_path),
        "artifacts_dir": str(artifacts_dir),
        "summary": summary,
        "missing_pairs": missing_pairs,
        "solver_versions": solver_versions,
        "total_results": len(results),
    }


def _commit_with_retry(vol: Any, attempts: int = 5) -> None:
    for idx in range(attempts):
        try:
            vol.commit()
            return
        except Exception:
            if idx + 1 == attempts:
                raise
            time.sleep(0.5 * (2**idx) + random.uniform(0.0, 0.5))


if modal is not None:
    app = modal.App(APP_NAME)
    cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True, version=2)
    cargo_vol = modal.Volume.from_name(CARGO_VOL_NAME, create_if_missing=True, version=2)
    results_vol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True, version=2)

    SOLCHECKER_BUILD_CMD = (
        "set -euo pipefail && "
        "mkdir -p /tmp/sc && cd /tmp/sc && "
        f"curl -fsSL '{SOLCHECKER_ZIP_URL}' -o testscript.zip && "
        "unzip -q testscript.zip && "
        "CHECKER_DIR=$(find /tmp/sc -type f -name Makefile -path '*/checker/Makefile' | head -n 1 | xargs dirname) && "
        "make -C \"$CHECKER_DIR\" CXX=g++ LINKCXX=g++ && "
        "cp \"$CHECKER_DIR\"/bin/solchecker* /usr/local/bin/solchecker && "
        "chmod +x /usr/local/bin/solchecker && "
        "rm -rf /tmp/sc"
    )

    runner_image = (
        modal.Image.micromamba(python_version="3.12")
        .apt_install(
            "build-essential",
            "libgmp-dev",
            "zlib1g-dev",
            "curl",
            "ca-certificates",
            "unzip",
        )
        .micromamba_install("highs", "scip", channels=["conda-forge"])
        .pip_install("popso==0.17.7")
        .run_commands(
            SOLCHECKER_BUILD_CMD,
            "which highs && highs --version | head -n 1 && which scip && scip --version | head -n 1 && which popso && popso --version | head -n 1 && test -x /usr/local/bin/solchecker",
        )
        .env(
            {
                "SOLCHECKER_BIN": REMOTE_SOLCHECKER_BIN,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
        )
        .add_local_file(
            BENCH_DIR / "bench.py",
            f"{REMOTE_APP_DIR}/benchmarks/bench.py",
            copy=False,
        )
        .add_local_dir(
            BENCH_DIR / "manifests",
            f"{REMOTE_APP_DIR}/benchmarks/manifests",
            copy=False,
        )
    )

    builder_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(
            "build-essential",
            "pkg-config",
            "curl",
            "ca-certificates",
        )
        .run_commands(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
            "sh -s -- -y --profile minimal --default-toolchain stable && "
            "ln -sf /root/.cargo/bin/cargo /usr/local/bin/cargo && "
            "ln -sf /root/.cargo/bin/rustc /usr/local/bin/rustc"
        )
        .env(
            {
                "CARGO_HOME": f"{REMOTE_CARGO_MOUNT}/cargo-home",
                "CARGO_TARGET_DIR": "/tmp/cargo-target",
            }
        )
    )

    @app.function(
        image=builder_image,
        volumes={REMOTE_CARGO_MOUNT: cargo_vol},
        cpu=4.0,
        memory=8192,
        timeout=900,
    )
    def build_rust_solver_remote(
        build_key: str,
        src_tar_gz: bytes,
        force: bool = False,
    ) -> dict[str, Any]:
        cargo_vol.reload()
        out_dir = Path(REMOTE_CARGO_MOUNT) / "builds" / build_key
        out_bin = out_dir / "edt-solver"
        rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()

        if out_bin.exists() and not force:
            solver_ver = subprocess.check_output([str(out_bin), "--version"], text=True).strip()
            return {
                "build_key": build_key,
                "cached": True,
                "binary_path": str(out_bin),
                "size_bytes": out_bin.stat().st_size,
                "rustc_version": rustc_ver,
                "solver_version": solver_ver,
                "build_s": 0.0,
            }

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="edt_build_") as td:
            src_dir = Path(td)
            with tarfile.open(fileobj=io.BytesIO(src_tar_gz), mode="r:gz") as tf:
                tf.extractall(src_dir, filter="data")
            subprocess.run(
                ["cargo", "build", "--release", "--bin", "edt-solver"],
                cwd=src_dir,
                check=True,
            )
            built = Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "edt-solver"
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp_bin = out_dir / f"edt-solver.tmp.{os.getpid()}"
            shutil.copy2(built, tmp_bin)
            tmp_bin.chmod(0o755)
            tmp_bin.replace(out_bin)
            _commit_with_retry(cargo_vol)

        elapsed = time.perf_counter() - t0
        solver_ver = subprocess.check_output([str(out_bin), "--version"], text=True).strip()
        return {
            "build_key": build_key,
            "cached": False,
            "binary_path": str(out_bin),
            "size_bytes": out_bin.stat().st_size,
            "rustc_version": rustc_ver,
            "solver_version": solver_ver,
            "build_s": round(elapsed, 2),
        }

    @app.function(
        image=runner_image,
        volumes={
            REMOTE_CACHE_MOUNT: cache_vol.read_only(),
            REMOTE_CARGO_MOUNT: cargo_vol.read_only(),
            REMOTE_RESULTS_MOUNT: results_vol,
        },
        cpu=1.0,
        memory=8192,
        timeout=1800,
        max_containers=90,
        retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
    )
    def solve_instance_remote(req: dict[str, Any]) -> dict[str, Any]:
        sys.path.insert(0, f"{REMOTE_APP_DIR}/benchmarks")
        import bench as remote_bench

        remote_bench.SOLCHECKER_BIN = Path(REMOTE_SOLCHECKER_BIN)
        remote_bench.SOLU_FILE = Path(REMOTE_APP_DIR) / "benchmarks" / "manifests" / "miplib2017-v38.solu"

        run_id = str(req["run_id"])
        instance_file = str(req["instance_file"])
        solvers = list(req["solvers"])
        time_limit = float(req["time_limit"])
        seed = int(req["seed"])
        build_key = str(req["build_key"])
        force = bool(req.get("force", False))
        rival_gap = req.get("rival_gap")
        arms = req.get("arms")

        mps_path = Path(REMOTE_CACHE_MOUNT) / "instances" / instance_file
        if not mps_path.exists():
            raise FileNotFoundError(f"Missing cached instance in volume: {mps_path}")

        arm_specs: list[tuple[str, str, Path | None, str | None, str | None]] = []
        if arms:
            for arm in arms:
                arm_label = str(arm["label"])
                arm_bin = Path(REMOTE_CARGO_MOUNT) / "builds" / str(arm["build_key"]) / "edt-solver"
                if not arm_bin.exists():
                    raise FileNotFoundError(f"Missing compiled edt-solver binary for arm '{arm_label}': {arm_bin}")
                arm_enable = str(arm.get("enable") or "").strip() or None
                arm_disable = str(arm.get("disable") or "").strip() or None
                arm_specs.append((arm_label, "edt-solver", arm_bin, arm_enable, arm_disable))
        else:
            solver_bin = Path(REMOTE_CARGO_MOUNT) / "builds" / build_key / "edt-solver"
            if "edt-solver" in solvers and not solver_bin.exists():
                raise FileNotFoundError(f"Missing compiled edt-solver binary: {solver_bin}")
            for solver in solvers:
                arm_specs.append(
                    (
                        solver,
                        solver,
                        solver_bin if remote_bench.is_rust_solver_name(solver) else None,
                        None,
                        None,
                    )
                )

        inst = remote_bench.instance_name(mps_path)
        solu_map = remote_bench.parse_solu(remote_bench.SOLU_FILE)

        run_root = Path(REMOTE_RESULTS_MOUNT) / run_id
        per_inst_dir = run_root / "per_instance" / inst
        artifacts_dir = run_root / "artifacts"
        cpu_model = read_cpu_model_linux()
        hostname = socket.gethostname()

        results_vol.reload()
        outcomes: list[dict[str, Any]] = []
        tmp_mps_dir: tempfile.TemporaryDirectory[str] | None = None
        plain_mps_path: Path | None = None

        try:
            for label, solver, cur_bin, arm_enable, arm_disable in arm_specs:
                ckpt_path = per_inst_dir / f"{label}.result.json"
                if ckpt_path.exists() and not force:
                    existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    r = existing["result"]
                    outcomes.append(
                        {
                            "instance": inst,
                            "solver": label,
                            "status": r["status"],
                            "wall_time_s": r["wall_time_s"],
                            "check_ok": r["check_ok"],
                            "solu_ok": r["solu_ok"],
                            "solchecker_ok": r["solchecker_ok"],
                            "cached": True,
                        }
                    )
                    continue

                solver_mps = mps_path
                if solver == "highs" and mps_path.suffix == ".gz":
                    if plain_mps_path is None:
                        tmp_mps_dir = tempfile.TemporaryDirectory(prefix="modal_mps_")
                        plain_mps_path = Path(tmp_mps_dir.name) / f"{inst}.mps"
                        with gzip.open(mps_path, "rb") as src_f, plain_mps_path.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                    solver_mps = plain_mps_path

                ver = remote_bench.solver_version(solver, solver_bin=cur_bin)
                arm_art_dir = (artifacts_dir / label) if arms else artifacts_dir
                res = remote_bench.eval_one(
                    solver_mps,
                    solver,
                    time_limit,
                    seed,
                    solu_map,
                    check_repeatability=False,
                    rival_gap=float(rival_gap) if rival_gap is not None else None,
                    solver_bin=cur_bin,
                    artifacts_dir=arm_art_dir,
                    artifact_name=inst,
                    disable=arm_disable,
                    enable=arm_enable,
                )
                res.solver = label
                if res.raw_trace_path:
                    trace_file = Path(res.raw_trace_path)
                    if trace_file.exists() and trace_file.suffix != ".gz":
                        gz_file = trace_file.with_name(trace_file.name + ".gz")
                        with trace_file.open("rb") as src_t, gzip.open(gz_file, "wb", compresslevel=6) as dst_t:
                            shutil.copyfileobj(src_t, dst_t)
                        trace_file.unlink()
                        res.raw_trace_path = str(gz_file)
                payload = {
                    "result": asdict(res),
                    "host": {
                        "cpu_model": cpu_model,
                        "hostname": hostname,
                        "platform": platform.platform(),
                        "solver_version": ver,
                        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    },
                }
                atomic_write_json(ckpt_path, payload)
                _commit_with_retry(results_vol)

                outcomes.append(
                    {
                        "instance": inst,
                        "solver": label,
                        "status": res.status,
                        "wall_time_s": round(res.wall_time_s, 3),
                        "cpu_time_s": round(res.cpu_time_s, 3) if res.cpu_time_s is not None else None,
                        "peak_rss_mb": round(res.peak_rss_mb, 1) if res.peak_rss_mb is not None else None,
                        "cpu_starved": res.cpu_starved,
                        "check_ok": res.check_ok,
                        "solu_ok": res.solu_ok,
                        "solchecker_ok": res.solchecker_ok,
                        "errors": res.errors,
                        "cached": False,
                    }
                )
        finally:
            if tmp_mps_dir is not None:
                tmp_mps_dir.cleanup()

        return {"instance": inst, "cpu_model": cpu_model, "outcomes": outcomes}

    def upload_miplib_cache_to_volume(instance_files: list[str]) -> dict[str, int]:
        existing: set[str] = set()
        try:
            for entry in cache_vol.listdir("instances", recursive=False):
                existing.add(Path(entry.path).name)
        except Exception:
            pass

        missing_local: list[str] = []
        to_upload: list[tuple[Path, str]] = []
        for fname in instance_files:
            if fname in existing:
                continue
            local_path = bench.CACHE_DIR / fname
            if not local_path.exists() or local_path.stat().st_size == 0:
                missing_local.append(fname)
            else:
                to_upload.append((local_path, f"instances/{fname}"))

        if missing_local:
            raise FileNotFoundError(
                f"{len(missing_local)} MIPLIB files missing locally under {bench.CACHE_DIR} "
                f"(first 5: {missing_local[:5]}). Run `python3 benchmarks/bench.py fetch --tier 2`."
            )

        if to_upload:
            print(f"Uploading {len(to_upload)} MIPLIB instances to Modal volume '{CACHE_VOL_NAME}' ...")
            with cache_vol.batch_upload(force=False) as batch:
                for local_path, remote_path in to_upload:
                    batch.put_file(str(local_path), remote_path)

        return {
            "already_present": len(instance_files) - len(to_upload),
            "uploaded": len(to_upload),
            "total": len(instance_files),
        }

    def download_run_from_volume(
        run_id: str,
        *,
        local_raw_dir: Path,
        local_artifacts_dir: Path,
        workers: int = 16,
    ) -> dict[str, int]:
        entries = results_vol.listdir(run_id, recursive=True)
        files_to_fetch: list[tuple[str, Path, int]] = []
        prefix_per_inst = f"{run_id}/per_instance/"
        prefix_artifacts = f"{run_id}/artifacts/"

        for entry in entries:
            if entry.type != modal.volume.FileEntryType.FILE:
                continue
            rel_remote = entry.path.lstrip("/")
            size = int(getattr(entry, "size", 0) or 0)
            if rel_remote.startswith(prefix_per_inst):
                sub = rel_remote[len(prefix_per_inst) :]
                dest = local_raw_dir / sub
            elif rel_remote.startswith(prefix_artifacts):
                sub = rel_remote[len(prefix_artifacts) :]
                dest = local_artifacts_dir / sub
            else:
                continue
            files_to_fetch.append((rel_remote, dest, size))

        downloaded = 0
        skipped = 0

        def _fetch(item: tuple[str, Path, int]) -> bool:
            remote_path, dest, expected_size = item
            if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + f".part.{random.randint(1000, 9999)}")
            with tmp.open("wb") as fh:
                results_vol.read_file_into_fileobj(remote_path, fh)
            tmp.replace(dest)
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for did_dl in ex.map(_fetch, files_to_fetch):
                if did_dl:
                    downloaded += 1
                else:
                    skipped += 1

        return {"downloaded": downloaded, "skipped": skipped, "total_files": len(files_to_fetch)}

    def _print_summary_table(bundle: dict[str, Any], solvers: list[str]) -> None:
        print("\n=== Modal Benchmark Summary ===")
        print(
            f"{'Solver':<14} {'Version':<24} {'Run':>5} {'Solved':>7} {'Fail':>5} "
            f"{'Feas':>5} {'SGM10s':>8} {'UnsolvGap%':>11} {'Starv':>6} {'Kill/TO':>8}"
        )
        print("-" * 104)
        versions = bundle.get("solver_versions") or {}
        for solver in solvers:
            s = bundle["summary"].get(solver, {})
            ver = str(versions.get(solver, "?"))[:23]
            sgm = f"{s['sgm_time_s']:.2f}" if s.get("sgm_time_s") is not None else "-"
            gap = (
                f"{s['mean_unsolved_gap_pct']:.2f}"
                if s.get("mean_unsolved_gap_pct") is not None
                else "-"
            )
            print(
                f"{solver:<14} {ver:<24} {s.get('total', 0):>5} {s.get('solved', 0):>7} "
                f"{s.get('failures', 0):>5} {s.get('feasible', 0):>5} {sgm:>8} {gap:>11} "
                f"{s.get('cpu_starved', 0):>6} {s.get('killed_or_timeout', 0):>8}"
            )
        print(f"\nCSV:       {bundle['csv_path']}")
        print(f"Meta:      {bundle['meta_path']}")
        print(f"JSON:      {bundle['json_path']}")
        print(f"Artifacts: {bundle['artifacts_dir']}")
        if bundle["missing_pairs"]:
            print(f"WARNING:   {len(bundle['missing_pairs'])} missing (instance, solver) pairs")

    @app.local_entrypoint()
    def main(
        mode: str = "sweep",
        tier: int = 2,
        solvers: str = "edt-solver,highs,scip",
        time_limit: float = 300.0,
        seed: int = 42,
        run_id: str = "",
        instances: str = "",
        panel: str = "",
        max_instances: int = 0,
        rival_gap: float = -1.0,
        base_build_key: str = "",
        arms_enable: str = "",
        force: bool = False,
        download_dir: str = "benchmarks/results/latest",
    ) -> None:
        parsed_enable_arms = parse_arms_enable(arms_enable) if arms_enable.strip() else []
        solver_list = [a["label"] for a in parsed_enable_arms] if parsed_enable_arms else parse_solver_list(solvers)
        if mode == "smoke" and not instances and not panel:
            panel = "smoke"
        eff_rival_gap = rival_gap if rival_gap >= 0.0 else None

        if mode == "upload-cache":
            inst_files = resolve_instance_filenames(
                tier=tier, instances_arg=instances, panel=panel, max_instances=max_instances
            )
            stats = upload_miplib_cache_to_volume(inst_files)
            print(json.dumps(stats, indent=2))
            return

        if mode == "build":
            build_key = compute_build_key()
            tar_bytes = pack_rust_source_tarball()
            print(f"Building Linux edt-solver ({build_key}, src_tar={len(tar_bytes) / 1024:.1f} KiB) ...")
            info = build_rust_solver_remote.remote(build_key, tar_bytes, force=force)
            print(json.dumps(info, indent=2))
            return

        out_root = Path(download_dir)
        if not out_root.is_absolute():
            out_root = ROOT / out_root
        out_root.mkdir(parents=True, exist_ok=True)

        if mode == "download":
            if not run_id:
                raise SystemExit("--run-id is required for --mode download")
            inst_files = resolve_instance_filenames(
                tier=tier, instances_arg=instances, panel=panel, max_instances=max_instances
            )
            local_raw_dir = out_root / f"{run_id}_raw"
            local_artifacts_dir = out_root / f"{run_id}_artifacts"
            dl = download_run_from_volume(
                run_id,
                local_raw_dir=local_raw_dir,
                local_artifacts_dir=local_artifacts_dir,
            )
            print(f"Downloaded run '{run_id}': {dl}")
            bundle = assemble_local_bundle(
                run_id=run_id,
                raw_dir=local_raw_dir,
                artifacts_dir=local_artifacts_dir,
                output_dir=out_root,
                expected_instances=inst_files if not instances or max_instances else None,
                expected_solvers=solver_list,
                time_limit=time_limit,
                seed=seed,
                tier=tier,
            )
            _print_summary_table(bundle, solver_list)
            return

        if mode not in ("sweep", "smoke", "ab", "arms"):
            raise SystemExit(f"Unsupported --mode '{mode}'")

        if mode == "ab":
            if not base_build_key.strip():
                raise SystemExit("--base-build-key is required for --mode ab")
            solver_list = ["base", "cand"]
        elif mode == "arms":
            if not parsed_enable_arms:
                raise SystemExit("--arms-enable is required for --mode arms")

        effective_run_id = run_id or make_run_id(tier, time_limit, mode)
        inst_files = resolve_instance_filenames(
            tier=tier, instances_arg=instances, panel=panel, max_instances=max_instances
        )
        print(
            f"Starting Modal {mode}: run_id={effective_run_id} | instances={len(inst_files)} | "
            f"solvers={solver_list} | time_limit={time_limit}s | seed={seed}"
        )

        cache_stats = upload_miplib_cache_to_volume(inst_files)
        print(f"MIPLIB cache volume ready: {cache_stats}")

        build_key = compute_build_key()
        build_info: dict[str, Any] = {}
        if mode in ("ab", "arms") or "edt-solver" in solver_list:
            tar_bytes = pack_rust_source_tarball()
            print(
                f"Ensuring Linux edt-solver binary ({build_key}, src_tar={len(tar_bytes) / 1024:.1f} KiB) ..."
            )
            build_info = build_rust_solver_remote.remote(build_key, tar_bytes, force=force)
            print(f"Build ready: {build_info}")

        base_arms_payload: list[dict[str, str]] | None
        if mode == "ab":
            base_arms_payload = [
                {"label": "base", "build_key": base_build_key.strip()},
                {"label": "cand", "build_key": build_key},
            ]
        elif mode == "arms":
            base_arms_payload = [
                {
                    "label": a["label"],
                    "build_key": build_key,
                    "enable": a["enable"],
                    "disable": a["disable"],
                }
                for a in parsed_enable_arms
            ]
        else:
            base_arms_payload = None
        requests = [
            {
                "run_id": effective_run_id,
                "instance_file": fname,
                "solvers": solver_list,
                "arms": (
                    (list(reversed(base_arms_payload)) if idx % 2 == 1 else list(base_arms_payload))
                    if base_arms_payload is not None
                    else None
                ),
                "time_limit": time_limit,
                "seed": seed,
                "build_key": build_key,
                "rival_gap": eff_rival_gap,
                "force": force,
            }
            for idx, fname in enumerate(inst_files)
        ]

        t0 = time.perf_counter()
        completed = 0
        failed_instances: list[str] = []
        for idx, res in enumerate(
            solve_instance_remote.map(requests, order_outputs=False, return_exceptions=True),
            start=1,
        ):
            if isinstance(res, Exception):
                failed_instances.append(str(res))
                print(f"[{idx:>3}/{len(requests)}] ERROR: {res}", flush=True)
                continue
            completed += 1
            inst = res["instance"]
            parts = []
            for o in res["outcomes"]:
                flag = "OK" if (o["check_ok"] and o["solu_ok"] and o["solchecker_ok"] is not False) else "FAIL"
                tag = "cached" if o.get("cached") else f"{o['wall_time_s']:.1f}s"
                parts.append(f"{o['solver']}={o['status']}({tag},{flag})")
            elapsed = time.perf_counter() - t0
            print(f"[{completed:>3}/{len(requests)} | {elapsed:>6.1f}s] {inst}: " + " | ".join(parts), flush=True)

        print(
            f"Sweep remote phase finished in {time.perf_counter() - t0:.1f}s "
            f"(completed={completed}/{len(requests)}, exceptions={len(failed_instances)})"
        )

        local_raw_dir = out_root / f"{effective_run_id}_raw"
        local_artifacts_dir = out_root / f"{effective_run_id}_artifacts"
        print(f"Downloading telemetry and results to {out_root} ...")
        dl = download_run_from_volume(
            effective_run_id,
            local_raw_dir=local_raw_dir,
            local_artifacts_dir=local_artifacts_dir,
        )
        print(f"Download complete: {dl}")

        bundle = assemble_local_bundle(
            run_id=effective_run_id,
            raw_dir=local_raw_dir,
            artifacts_dir=local_artifacts_dir,
            output_dir=out_root,
            expected_instances=inst_files,
            expected_solvers=solver_list,
            time_limit=time_limit,
            seed=seed,
            tier=tier,
            build_info=build_info,
        )
        _print_summary_table(bundle, solver_list)
