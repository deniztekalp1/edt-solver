#!/usr/bin/env python3
"""Deterministic row and column permutation for standard free-format MPS files."""

from __future__ import annotations

import gzip
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SECTIONS = frozenset(
    {"NAME", "OBJSENSE", "OBJNAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA"}
)
SHUFFLABLE_ROW_SENSES = frozenset({"L", "G", "E"})
POST_COLUMN_SECTIONS = frozenset({"RHS", "RANGES", "BOUNDS", "ENDATA"})


@dataclass(frozen=True)
class PermutedMps:
    text: str
    order_id: int
    orig_sha256: str
    input_sha256: str
    num_rows_shuffled: int
    num_col_groups_shuffled: int


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_mps_text(path: Path) -> str:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


def _find_sections(lines: list[str]) -> list[tuple[int, str]]:
    sections: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if not line or line[0] in (" ", "\t", "*") or not line.strip():
            continue
        header = line.split()[0]
        if header not in SUPPORTED_SECTIONS:
            raise ValueError(f"unsupported MPS section '{header}' on line {idx + 1}")
        sections.append((idx, header))
    return sections


def _flush_column_groups(
    groups: list[list[str]],
    rng: random.Random,
    out: list[str],
) -> int:
    if not groups:
        return 0
    count = len(groups)
    rng.shuffle(groups)
    for group in groups:
        out.extend(group)
    groups.clear()
    return count


def permute_mps_text(text: str, order_id: int) -> PermutedMps:
    """Deterministically shuffles L/G/E rows and marker-scoped column groups.

    Preserves NAME, OBJSENSE, OBJNAME, N-row objective selection, intra-column entry order,
    integer marker regions, RHS, RANGES, BOUNDS, and ENDATA. Raises ValueError on unsupported
    sections, split columns, or malformed column records.
    """
    if isinstance(order_id, bool) or order_id < 0:
        raise ValueError(f"order_id must be a non-negative integer, got {order_id!r}")

    orig_hash = sha256_text(text)
    if order_id == 0:
        return PermutedMps(
            text=text,
            order_id=0,
            orig_sha256=orig_hash,
            input_sha256=orig_hash,
            num_rows_shuffled=0,
            num_col_groups_shuffled=0,
        )

    lines = text.splitlines(keepends=True)
    sections = _find_sections(lines)
    headers = [h for _, h in sections]
    if "ROWS" not in headers or "COLUMNS" not in headers:
        raise ValueError(f"MPS missing ROWS or COLUMNS section: {headers}")
    r_sec = headers.index("ROWS")
    c_sec = headers.index("COLUMNS")
    if c_sec != r_sec + 1:
        raise ValueError(f"expected COLUMNS immediately after ROWS, got {headers}")
    if c_sec + 1 >= len(sections) or headers[c_sec + 1] not in POST_COLUMN_SECTIONS:
        raise ValueError(f"unexpected section following COLUMNS: {headers}")

    rng = random.Random(order_id)

    row_start = sections[r_sec][0] + 1
    row_end = sections[c_sec][0]
    row_indices: list[int] = []
    for idx in range(row_start, row_end):
        line = lines[idx]
        if not line.strip() or line.startswith("*"):
            continue
        sense = line.split()[0]
        if sense in SHUFFLABLE_ROW_SENSES:
            row_indices.append(idx)
        elif sense != "N":
            raise ValueError(f"unsupported ROWS sense '{sense}' on line {idx + 1}")

    shuffled_rows = [lines[idx] for idx in row_indices]
    rng.shuffle(shuffled_rows)
    for idx, line in zip(row_indices, shuffled_rows):
        lines[idx] = line

    col_start = sections[c_sec][0] + 1
    col_end = sections[c_sec + 1][0]
    groups: list[list[str]] = []
    col_out: list[str] = []
    seen_cols: set[str] = set()
    shuffled_groups_count = 0

    for idx in range(col_start, col_end):
        line = lines[idx]
        if not line.strip() or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "'MARKER'":
            shuffled_groups_count += _flush_column_groups(groups, rng, col_out)
            col_out.append(line)
            continue
        if len(parts) < 3 or (len(parts) - 1) % 2 != 0:
            raise ValueError(f"malformed COLUMNS record on line {idx + 1}: {line.strip()!r}")
        col_name = parts[0]
        if not groups or groups[-1][0].split()[0] != col_name:
            if col_name in seen_cols:
                raise ValueError(f"non-contiguous column '{col_name}' on line {idx + 1}")
            seen_cols.add(col_name)
            groups.append([])
        groups[-1].append(line)

    shuffled_groups_count += _flush_column_groups(groups, rng, col_out)

    permuted_text = "".join(lines[:col_start] + col_out + lines[col_end:])
    return PermutedMps(
        text=permuted_text,
        order_id=order_id,
        orig_sha256=orig_hash,
        input_sha256=sha256_text(permuted_text),
        num_rows_shuffled=len(row_indices),
        num_col_groups_shuffled=shuffled_groups_count,
    )


def materialize_permuted_mps(
    orig_mps: Path,
    order_id: int,
    out_dir: Path,
) -> tuple[Path, str, str]:
    """Writes a deterministic permuted `.mps` for `order_id > 0` or returns `orig_mps` for 0.

    Returns `(solver_input_path, orig_sha256, input_sha256)`.
    """
    text = read_mps_text(orig_mps)
    perm = permute_mps_text(text, order_id)
    if order_id == 0:
        return orig_mps, perm.orig_sha256, perm.input_sha256
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = orig_mps.name
    if stem.endswith(".mps.gz"):
        stem = stem[: -len(".mps.gz")]
    elif stem.endswith(".mps"):
        stem = stem[: -len(".mps")]
    out_path = out_dir / f"{stem}.order{order_id}.mps"
    out_path.write_text(perm.text, encoding="utf-8")
    return out_path, perm.orig_sha256, perm.input_sha256
