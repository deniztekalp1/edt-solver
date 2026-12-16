"""Pure-Python MPS parser, cut-overlay writer, and HiGHS LP/MIP oracle helpers.

Designed for mathematical discovery experiments under benchmarks/studies/discovery/.
No external Python dependencies required (standard library + `highs` CLI only).
"""

from __future__ import annotations

import gzip
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

INF = float("inf")


def default_cache_dir() -> Path:
    """Locate cached MIPLIB instances (supports both repo root and git worktrees)."""
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    candidates = [
        repo_root / "benchmarks" / "cache" / "instances",
        Path("/Users/deniztekalp/Desktop/solver/benchmarks/cache/instances"),
    ]
    for p in candidates:
        if p.is_dir():
            return p
    return candidates[0]


def default_solu_path() -> Optional[Path]:
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    for p in (
        repo_root / "benchmarks" / "manifests" / "miplib2017-v38.solu",
        Path("/Users/deniztekalp/Desktop/solver/benchmarks/manifests/miplib2017-v38.solu"),
    ):
        if p.is_file():
            return p
    return None


def load_solu(path: Optional[Path] = None) -> Dict[str, Tuple[str, Optional[float]]]:
    """Parse MIPLIB .solu file into {instance_name: (tag, value_or_None)}."""
    p = path or default_solu_path()
    out: Dict[str, Tuple[str, Optional[float]]] = {}
    if p is None or not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            tag, name = parts[0], parts[1]
            val = float(parts[2]) if len(parts) >= 3 else None
            out[name] = (tag, val)
    return out


@dataclass
class MpsModel:
    name: str
    obj_name: str
    obj_sense: int  # +1 for minimize, -1 for maximize
    obj_offset: float = 0.0
    col_names: List[str] = field(default_factory=list)
    col_index: Dict[str, int] = field(default_factory=dict)
    obj: List[float] = field(default_factory=list)
    lb: List[float] = field(default_factory=list)
    ub: List[float] = field(default_factory=list)
    is_int: List[bool] = field(default_factory=list)
    row_names: List[str] = field(default_factory=list)
    row_index: Dict[str, int] = field(default_factory=dict)
    row_sense: List[str] = field(default_factory=list)  # 'L', 'G', 'E'
    row_lhs: List[float] = field(default_factory=list)
    row_rhs: List[float] = field(default_factory=list)
    rows: List[List[Tuple[int, float]]] = field(default_factory=list)
    col_rows: List[List[Tuple[int, float]]] = field(default_factory=list)

    @property
    def num_rows(self) -> int:
        return len(self.row_names)

    @property
    def num_cols(self) -> int:
        return len(self.col_names)

    @property
    def nnz(self) -> int:
        return sum(len(r) for r in self.rows)

    def is_binary(self, j: int) -> bool:
        return (
            self.is_int[j]
            and self.lb[j] >= -1e-9
            and self.ub[j] <= 1.0 + 1e-9
            and self.ub[j] > 0.5
            and self.lb[j] < 0.5
        )

    def is_fixed(self, j: int) -> bool:
        return math.isfinite(self.lb[j]) and abs(self.ub[j] - self.lb[j]) <= 1e-9

    def build_col_index(self) -> None:
        self.col_rows = [[] for _ in range(self.num_cols)]
        for i, row in enumerate(self.rows):
            for j, a in row:
                self.col_rows[j].append((i, a))

    def eval_obj(self, x: Sequence[float]) -> float:
        s = self.obj_offset
        for j, c in enumerate(self.obj):
            if c != 0.0:
                s += c * x[j]
        return s


@dataclass
class Cut:
    """Linear inequality: sum(coeff * x[col]) <= rhs (if sense == 'L') or >= rhs ('G')."""

    terms: List[Tuple[int, float]]
    sense: str  # 'L' or 'G'
    rhs: float
    family: str = "cut"

    def lhs_value(self, x: Sequence[float]) -> float:
        return sum(a * x[j] for j, a in self.terms)

    def violation(self, x: Sequence[float]) -> float:
        val = self.lhs_value(x)
        if self.sense == "L":
            return val - self.rhs
        return self.rhs - val

    def is_satisfied(self, x: Sequence[float], tol: float = 1e-6) -> bool:
        return self.violation(x) <= tol

    def normalized_leq(self) -> Tuple[List[Tuple[int, float]], float]:
        """Return (terms, rhs) representing sum(a_j x_j) <= rhs, with consolidated indices."""
        acc: Dict[int, float] = {}
        sign = 1.0 if self.sense == "L" else -1.0
        for j, a in self.terms:
            v = acc.get(j, 0.0) + sign * a
            if abs(v) <= 1e-13:
                acc.pop(j, None)
            else:
                acc[j] = v
        items = sorted(acc.items())
        return items, sign * self.rhs


def parse_mps(path: Path) -> MpsModel:
    """Parse an uncompressed or .gz MPS file into MpsModel."""
    opener = gzip.open if path.suffix == ".gz" else open
    name = path.stem
    obj_sense = 1
    obj_name: Optional[str] = None
    row_names: List[str] = []
    row_index: Dict[str, int] = {}
    row_sense: List[str] = []
    raw_rhs: List[float] = []

    col_names: List[str] = []
    col_index: Dict[str, int] = {}
    obj: List[float] = []
    is_int: List[bool] = []
    in_int_marker = False
    # Track explicit bound flags to handle MPS default rules accurately
    lb: List[float] = []
    ub: List[float] = []
    has_lb: List[bool] = []
    has_ub: List[bool] = []
    int_from_marker: List[bool] = []

    row_maps: List[Dict[int, float]] = []
    obj_offset = 0.0

    rhs_set_name: Optional[str] = None
    range_set_name: Optional[str] = None
    bound_set_name: Optional[str] = None
    ranges: Dict[int, float] = {}

    section = ""
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line[0] == "*":
                continue
            stripped = line.strip()
            if not stripped:
                continue
            if not line[0].isspace():
                toks = stripped.split()
                section = toks[0].upper()
                if section == "NAME" and len(toks) > 1:
                    name = toks[1]
                elif section == "ENDATA":
                    break
                continue

            toks = stripped.split()
            if section == "OBJSENSE":
                if toks[0].upper().startswith("MAX"):
                    obj_sense = -1
                else:
                    obj_sense = 1
            elif section == "ROWS":
                s = toks[0].upper()
                rname = toks[1]
                if s == "N":
                    if obj_name is None:
                        obj_name = rname
                elif s in ("L", "G", "E"):
                    ridx = len(row_names)
                    row_names.append(rname)
                    row_index[rname] = ridx
                    row_sense.append(s)
                    raw_rhs.append(0.0)
                    row_maps.append({})
            elif section == "COLUMNS":
                if len(toks) >= 3 and toks[1].strip("'\"") == "MARKER":
                    marker = toks[2].strip("'\"")
                    if marker == "INTORG":
                        in_int_marker = True
                    elif marker == "INTEND":
                        in_int_marker = False
                    continue
                cname = toks[0]
                cidx = col_index.get(cname)
                if cidx is None:
                    cidx = len(col_names)
                    col_names.append(cname)
                    col_index[cname] = cidx
                    obj.append(0.0)
                    is_int.append(in_int_marker)
                    int_from_marker.append(in_int_marker)
                    lb.append(0.0)
                    ub.append(INF)
                    has_lb.append(False)
                    has_ub.append(False)
                i = 1
                while i + 1 < len(toks):
                    rname = toks[i]
                    val = float(toks[i + 1])
                    i += 2
                    if val == 0.0:
                        continue
                    if rname == obj_name:
                        obj[cidx] += val
                    else:
                        ridx = row_index.get(rname)
                        if ridx is not None:
                            rm = row_maps[ridx]
                            rm[cidx] = rm.get(cidx, 0.0) + val
            elif section == "RHS":
                # Standard MPS: RHS vector name can be omitted in fixed-format or present in free-format.
                # If odd number of tokens (name r1 v1 [r2 v2]), first token is vector name.
                if len(toks) % 2 == 1:
                    vec = toks[0]
                    pairs_start = 1
                else:
                    vec = ""
                    pairs_start = 0
                if rhs_set_name is None:
                    rhs_set_name = vec
                elif vec != rhs_set_name:
                    continue
                i = pairs_start
                while i + 1 < len(toks):
                    rname = toks[i]
                    val = float(toks[i + 1])
                    i += 2
                    if rname == obj_name:
                        obj_offset = -val
                    else:
                        ridx = row_index.get(rname)
                        if ridx is not None:
                            raw_rhs[ridx] = val
            elif section == "RANGES":
                if len(toks) % 2 == 1:
                    vec = toks[0]
                    pairs_start = 1
                else:
                    vec = ""
                    pairs_start = 0
                if range_set_name is None:
                    range_set_name = vec
                elif vec != range_set_name:
                    continue
                i = pairs_start
                while i + 1 < len(toks):
                    rname = toks[i]
                    val = float(toks[i + 1])
                    i += 2
                    ridx = row_index.get(rname)
                    if ridx is not None:
                        ranges[ridx] = val
            elif section == "BOUNDS":
                btype = toks[0].upper()
                # Format: TYPE [BNDNAME] COL [VAL]
                if btype in ("FR", "MI", "PL", "BV"):
                    if len(toks) == 2:
                        bvec, cname = "", toks[1]
                    else:
                        bvec, cname = toks[1], toks[2]
                    val = None
                else:
                    if len(toks) == 3:
                        bvec, cname, val = "", toks[1], float(toks[2])
                    else:
                        bvec, cname, val = toks[1], toks[2], float(toks[3])
                if bound_set_name is None:
                    bound_set_name = bvec
                elif bvec != bound_set_name:
                    continue
                cidx = col_index.get(cname)
                if cidx is None:
                    continue
                if btype == "LO":
                    assert val is not None
                    lb[cidx] = val
                    has_lb[cidx] = True
                elif btype == "UP":
                    assert val is not None
                    ub[cidx] = val
                    has_ub[cidx] = True
                    if val < 0.0 and not has_lb[cidx]:
                        lb[cidx] = -INF
                elif btype == "FX":
                    assert val is not None
                    lb[cidx] = val
                    ub[cidx] = val
                    has_lb[cidx] = True
                    has_ub[cidx] = True
                elif btype == "FR":
                    lb[cidx] = -INF
                    ub[cidx] = INF
                    has_lb[cidx] = True
                    has_ub[cidx] = True
                elif btype == "MI":
                    lb[cidx] = -INF
                    has_lb[cidx] = True
                    if not has_ub[cidx]:
                        ub[cidx] = 0.0
                elif btype == "PL":
                    ub[cidx] = INF
                    has_ub[cidx] = True
                elif btype == "BV":
                    is_int[cidx] = True
                    lb[cidx] = 0.0
                    ub[cidx] = 1.0
                    has_lb[cidx] = True
                    has_ub[cidx] = True
                elif btype == "LI":
                    assert val is not None
                    is_int[cidx] = True
                    lb[cidx] = val
                    has_lb[cidx] = True
                elif btype == "UI":
                    assert val is not None
                    is_int[cidx] = True
                    ub[cidx] = val
                    has_ub[cidx] = True
                    if val < 0.0 and not has_lb[cidx]:
                        lb[cidx] = -INF

    # MPS standard for INTORG variables without explicit upper bound:
    # In MIPLIB/CPLEX/HiGHS, INTORG variables default to binary [0, 1] unless an
    # explicit bound (UP/UI/PL/FR/LI/LO) sets otherwise.
    for j in range(len(col_names)):
        if int_from_marker[j] and not has_ub[j] and not has_lb[j]:
            ub[j] = 1.0

    row_lhs: List[float] = []
    row_rhs: List[float] = []
    for i, s in enumerate(row_sense):
        b = raw_rhs[i]
        if i in ranges:
            r = ranges[i]
            if s == "G":
                row_lhs.append(b)
                row_rhs.append(b + abs(r))
            elif s == "L":
                row_lhs.append(b - abs(r))
                row_rhs.append(b)
            else:  # 'E'
                if r >= 0.0:
                    row_lhs.append(b)
                    row_rhs.append(b + r)
                else:
                    row_lhs.append(b + r)
                    row_rhs.append(b)
        else:
            if s == "L":
                row_lhs.append(-INF)
                row_rhs.append(b)
            elif s == "G":
                row_lhs.append(b)
                row_rhs.append(INF)
            else:
                row_lhs.append(b)
                row_rhs.append(b)

    rows = [sorted((j, v) for j, v in rm.items() if abs(v) > 1e-15) for rm in row_maps]
    model = MpsModel(
        name=name,
        obj_name=obj_name or "OBJ",
        obj_sense=obj_sense,
        obj_offset=obj_offset,
        col_names=col_names,
        col_index=col_index,
        obj=obj,
        lb=lb,
        ub=ub,
        is_int=is_int,
        row_names=row_names,
        row_index=row_index,
        row_sense=row_sense,
        row_lhs=row_lhs,
        row_rhs=row_rhs,
        rows=rows,
    )
    model.build_col_index()
    return model


def write_mps(model: MpsModel, path: Path, extra_cuts: Sequence[Cut] = (), relax: bool = False) -> None:
    """Write an MpsModel (plus optional cuts) to an MPS file."""
    with path.open("w", encoding="utf-8") as out:
        out.write(f"NAME          {model.name}\n")
        if model.obj_sense < 0:
            out.write("OBJSENSE\n MAX\n")
        out.write("ROWS\n")
        out.write(f" N  {model.obj_name}\n")
        for i, rname in enumerate(model.row_names):
            out.write(f" {model.row_sense[i]}  {rname}\n")
        for k, cut in enumerate(extra_cuts):
            out.write(f" {cut.sense}  DCUT{k}\n")

        # Build column entries including extra cuts
        cut_col_entries: Dict[int, List[Tuple[str, float]]] = {}
        for k, cut in enumerate(extra_cuts):
            cname_row = f"DCUT{k}"
            for j, a in cut.terms:
                if abs(a) > 1e-14:
                    cut_col_entries.setdefault(j, []).append((cname_row, a))

        out.write("COLUMNS\n")
        in_int = False
        marker_id = 0
        for j, cname in enumerate(model.col_names):
            want_int = (not relax) and model.is_int[j]
            if want_int and not in_int:
                out.write(f"    M{marker_id} 'MARKER' 'INTORG'\n")
                marker_id += 1
                in_int = True
            elif not want_int and in_int:
                out.write(f"    M{marker_id} 'MARKER' 'INTEND'\n")
                marker_id += 1
                in_int = False
            entries: List[Tuple[str, float]] = []
            if model.obj[j] != 0.0:
                entries.append((model.obj_name, model.obj[j]))
            for ridx, a in model.col_rows[j]:
                entries.append((model.row_names[ridx], a))
            entries.extend(cut_col_entries.get(j, ()))
            if not entries:
                # Emit zero objective entry so HiGHS retains the column
                entries.append((model.obj_name, 0.0))
            for rname, a in entries:
                out.write(f"    {cname} {rname} {a:.15g}\n")
        if in_int:
            out.write(f"    M{marker_id} 'MARKER' 'INTEND'\n")

        out.write("RHS\n")
        if model.obj_offset != 0.0:
            out.write(f"    RHS1 {model.obj_name} {-model.obj_offset:.15g}\n")
        for i, rname in enumerate(model.row_names):
            s = model.row_sense[i]
            val = model.row_rhs[i] if s in ("L", "E") else model.row_lhs[i]
            if val != 0.0:
                out.write(f"    RHS1 {rname} {val:.15g}\n")
        for k, cut in enumerate(extra_cuts):
            if cut.rhs != 0.0:
                out.write(f"    RHS1 DCUT{k} {cut.rhs:.15g}\n")

        # RANGES if any
        range_lines: List[str] = []
        for i, rname in enumerate(model.row_names):
            s = model.row_sense[i]
            lo, hi = model.row_lhs[i], model.row_rhs[i]
            if s == "L" and math.isfinite(lo):
                range_lines.append(f"    RNG1 {rname} {hi - lo:.15g}\n")
            elif s == "G" and math.isfinite(hi):
                range_lines.append(f"    RNG1 {rname} {hi - lo:.15g}\n")
            elif s == "E" and abs(hi - lo) > 1e-12:
                range_lines.append(f"    RNG1 {rname} {hi - lo:.15g}\n")
        if range_lines:
            out.write("RANGES\n")
            out.writelines(range_lines)

        out.write("BOUNDS\n")
        for j, cname in enumerate(model.col_names):
            lo, hi = model.lb[j], model.ub[j]
            if not math.isfinite(lo) and not math.isfinite(hi):
                out.write(f" FR BND1 {cname}\n")
            elif math.isfinite(lo) and math.isfinite(hi) and abs(hi - lo) <= 1e-12:
                out.write(f" FX BND1 {cname} {lo:.15g}\n")
            else:
                if not math.isfinite(lo):
                    out.write(f" MI BND1 {cname}\n")
                elif lo != 0.0:
                    out.write(f" LO BND1 {cname} {lo:.15g}\n")
                if math.isfinite(hi):
                    out.write(f" UP BND1 {cname} {hi:.15g}\n")
                elif (not relax) and model.is_int[j]:
                    out.write(f" PL BND1 {cname}\n")
        out.write("ENDATA\n")


def overlay_cuts_on_mps(orig_path: Path, out_path: Path, model: MpsModel, cuts: Sequence[Cut]) -> None:
    """Overlay linear cut rows directly onto an existing .mps / .mps.gz file without altering base rows/bounds."""
    if not cuts:
        # Just decompress/copy
        opener = gzip.open if orig_path.suffix == ".gz" else open
        with opener(orig_path, "rt", encoding="utf-8", errors="replace") as src, out_path.open("w", encoding="utf-8") as dst:
            dst.write(src.read())
        return

    # Map column name -> list of (cut_row_name, coeff)
    col_additions: Dict[str, List[Tuple[str, float]]] = {}
    for k, cut in enumerate(cuts):
        rname = f"__DCUT_{k}"
        for j, a in cut.terms:
            if abs(a) > 1e-14:
                col_additions.setdefault(model.col_names[j], []).append((rname, a))

    opener = gzip.open if orig_path.suffix == ".gz" else open
    section = ""
    emitted_rows = False
    emitted_rhs = False
    rhs_vec_name: Optional[str] = None
    in_int = False
    seen_cols: set[str] = set()

    with opener(orig_path, "rt", encoding="utf-8", errors="replace") as src, out_path.open("w", encoding="utf-8") as dst:
        for line in src:
            is_header = bool(line) and line[0] != "*" and not line[0].isspace() and line.strip() != ""
            if is_header:
                next_sec = line.strip().split()[0].upper()
                # Before leaving ROWS, append new cut rows
                if section == "ROWS" and not emitted_rows:
                    for k, cut in enumerate(cuts):
                        dst.write(f" {cut.sense}  __DCUT_{k}\n")
                    emitted_rows = True
                # Before leaving COLUMNS, emit any columns that had additions not yet flushed
                if section == "COLUMNS" and col_additions:
                    if in_int:
                        dst.write("    __DCUT_MEND 'MARKER' 'INTEND'\n")
                        in_int = False
                    for cname, pairs in list(col_additions.items()):
                        for rname, a in pairs:
                            dst.write(f"    {cname} {rname} {a:.15g}\n")
                    col_additions.clear()
                # Before leaving RHS, emit cut RHS entries
                if section == "RHS" and not emitted_rhs:
                    vec = rhs_vec_name if rhs_vec_name is not None else "RHS1"
                    for k, cut in enumerate(cuts):
                        if cut.rhs != 0.0:
                            dst.write(f"    {vec} __DCUT_{k} {cut.rhs:.15g}\n")
                    emitted_rhs = True
                # If file had no RHS section at all (jumping from COLUMNS straight to BOUNDS/ENDATA)
                if next_sec in ("RANGES", "BOUNDS", "ENDATA") and not emitted_rhs:
                    dst.write("RHS\n")
                    for k, cut in enumerate(cuts):
                        if cut.rhs != 0.0:
                            dst.write(f"    RHS1 __DCUT_{k} {cut.rhs:.15g}\n")
                    emitted_rhs = True

                section = next_sec
                dst.write(line)
                continue

            if section == "COLUMNS" and line and line[0] != "*":
                toks = line.strip().split()
                if len(toks) >= 3 and toks[1].strip("'\"") == "MARKER":
                    marker = toks[2].strip("'\"")
                    if marker == "INTORG":
                        in_int = True
                    elif marker == "INTEND":
                        in_int = False
                    dst.write(line)
                    continue
                dst.write(line)
                if toks:
                    cname = toks[0]
                    if cname in col_additions:
                        for rname, a in col_additions.pop(cname):
                            dst.write(f"    {cname} {rname} {a:.15g}\n")
                        seen_cols.add(cname)
                continue

            if section == "RHS" and line and line[0] != "*":
                toks = line.strip().split()
                if toks and rhs_vec_name is None:
                    rhs_vec_name = toks[0] if len(toks) % 2 == 1 else "RHS1"
                dst.write(line)
                continue

            dst.write(line)


@dataclass
class HighsResult:
    status: str  # 'OPTIMAL', 'INFEASIBLE', 'UNBOUNDED', 'TIME_LIMIT', 'ERROR'
    obj: Optional[float]
    iters: int
    wall_s: float
    primal: Optional[List[float]] = None


_OBJ_RE = re.compile(r"(?:Objective value\s*:\s*|Primal bound\s+)([+-]?[0-9.eE+-]+)")
_ITERS_RE = re.compile(r"(?:Simplex\s+iterations\s*:\s*|LP iterations\s+)(\d+)")
_STATUS_RE = re.compile(r"(?:Model status\s*:\s*|^\s*Status\s+)(.+)", re.MULTILINE)


def solve_highs(
    mps_path: Path,
    model: Optional[MpsModel] = None,
    *,
    relax: bool = True,
    time_limit: float = 10.0,
    presolve: str = "on",
    get_primal: bool = True,
) -> HighsResult:
    """Invoke HiGHS CLI to solve LP relaxation (or MIP) and parse status, objective, and primal values."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="disc_highs_") as td:
        td_path = Path(td)
        opt_file = td_path / "opts.txt"
        sol_file = td_path / "sol.txt"
        opts = [
            f"solve_relaxation = {'true' if relax else 'false'}",
            "output_flag = true",
            f"time_limit = {time_limit}",
            "mip_rel_gap = 1e-6",
            "mip_abs_gap = 1e-6",
        ]
        opt_file.write_text("\n".join(opts) + "\n", encoding="utf-8")
        cmd = [
            "highs",
            str(mps_path),
            "--options_file",
            str(opt_file),
            "--presolve",
            presolve,
            "--threads",
            "1",
            "--parallel",
            "off",
            "--random_seed",
            "42",
        ]
        if get_primal:
            cmd += ["--solution_file", str(sol_file)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_s = time.perf_counter() - t0
        out = proc.stdout + "\n" + proc.stderr

        status = "ERROR"
        m_st = _STATUS_RE.search(out)
        if m_st:
            raw = m_st.group(1).strip().lower()
            if "optimal" in raw:
                status = "OPTIMAL"
            elif "infeasible" in raw and "unbounded" not in raw:
                status = "INFEASIBLE"
            elif "unbounded" in raw:
                status = "UNBOUNDED"
            elif "time limit" in raw:
                status = "TIME_LIMIT"
            else:
                status = raw.upper()

        m_obj = _OBJ_RE.search(out)
        obj = float(m_obj.group(1)) if m_obj else None
        m_it = _ITERS_RE.search(out)
        iters = int(m_it.group(1)) if m_it else 0

        primal: Optional[List[float]] = None
        if get_primal and model is not None and sol_file.is_file():
            vals = [0.0] * model.num_cols
            in_cols = False
            found_feasible = False
            with sol_file.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if s == "Feasible":
                        found_feasible = True
                    elif s.startswith("# Columns"):
                        in_cols = True
                    elif s.startswith("# Rows"):
                        break
                    elif in_cols and s:
                        parts = s.split()
                        if len(parts) >= 2:
                            j = model.col_index.get(parts[0])
                            if j is not None:
                                vals[j] = float(parts[1])
            if found_feasible:
                primal = vals

        return HighsResult(status=status, obj=obj, iters=iters, wall_s=wall_s, primal=primal)


def solve_lp_with_cuts(
    orig_path: Path,
    model: MpsModel,
    cuts: Sequence[Cut],
    *,
    time_limit: float = 15.0,
    presolve: str = "on",
    get_primal: bool = True,
) -> HighsResult:
    """Solve LP relaxation of orig_path with extra cuts overlaid."""
    with tempfile.TemporaryDirectory(prefix="disc_overlay_") as td:
        mod_path = Path(td) / "with_cuts.mps"
        overlay_cuts_on_mps(orig_path, mod_path, model, cuts)
        return solve_highs(
            mod_path,
            model,
            relax=True,
            time_limit=time_limit,
            presolve=presolve,
            get_primal=get_primal,
        )
