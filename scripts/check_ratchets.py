#!/usr/bin/env python3
"""CI code-health ratchet enforcing architectural and static-analysis boundaries.

Prevents monolith regrowth, new `clippy::too_many_lines` / `too_many_arguments`
waivers, and unauthorized bypasses of `clippy.toml` `disallowed-types` (such as
raw `std::time::Instant` or `std::collections::HashMap` / `HashSet`).

Any newly created Rust file must satisfy:
  - production LOC <= DEFAULT_MAX_PROD_LINES (650)
  - 0 `too_many_lines` / `too_many_arguments` waivers
  - 0 `disallowed_types` waivers

Legacy files listed below are ratcheted at their current baseline and must only
shrink over time.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MAX_PROD_LINES = 650

# Per-file legacy ceilings: (max_prod_lines, max_too_many_waivers).
# Ratchet strictly downward as monoliths are split.
LEGACY_CEILINGS: dict[str, tuple[int, int]] = {
    "crates/solver-core/src/cuts/mod.rs": (2750, 17),
    "crates/solver-core/src/lp/dual_simplex.rs": (2300, 6),
    "crates/solver-core/src/lp/lu.rs": (1400, 7),
    "crates/solver-core/src/presolve/mod.rs": (2700, 16),
    "crates/solver-core/src/search/feas_jump.rs": (990, 4),
    "crates/solver-core/src/search/heuristics.rs": (1340, 12),
    "crates/solver-core/src/search/mod.rs": (4250, 15),
    "crates/solver-core/tests/metamorphic_and_exhaustive.rs": (750, 2),
    "crates/solver-mps/src/lib.rs": (650, 1),
}

# Only `budget.rs` may allow `disallowed_types` (to encapsulate `std::time::Instant`).
ALLOWED_DISALLOWED_TYPES_FILES: set[str] = {
    "crates/solver-core/src/budget.rs",
}

WAIVER_RE = re.compile(r"too_many_(?:lines|arguments)")


def prod_line_count(rel: str, lines: list[str]) -> int:
    if "/tests/" in rel:
        return len(lines)
    for idx, line in enumerate(lines):
        if line.strip() == "mod tests {":
            return idx
    return len(lines)


def check_repo(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    rs_files = sorted((root / "crates").rglob("*.rs"))
    total_waivers = 0
    total_prod = 0

    for path in rs_files:
        rel = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        prod = prod_line_count(rel, lines)
        total_prod += prod

        waivers = sum(
            len(WAIVER_RE.findall(line))
            for line in lines
            if "allow(" in line and not line.lstrip().startswith("//")
        )
        total_waivers += waivers

        disallowed_allows = sum(
            1
            for line in lines
            if "allow(" in line
            and "disallowed_types" in line
            and not line.lstrip().startswith("//")
        )

        max_prod, max_waivers = LEGACY_CEILINGS.get(rel, (DEFAULT_MAX_PROD_LINES, 0))
        if prod > max_prod:
            errors.append(
                f"{rel}: prod LOC {prod} exceeds ratchet ceiling {max_prod} "
                f"(split module or extract helpers instead of growing file)"
            )
        if waivers > max_waivers:
            errors.append(
                f"{rel}: {waivers} too_many_lines/arguments waivers exceed ratchet ceiling {max_waivers} "
                f"(refactor into smaller functions/structs instead of adding #[allow])"
            )
        if disallowed_allows > 0 and rel not in ALLOWED_DISALLOWED_TYPES_FILES:
            errors.append(
                f"{rel}: unauthorized #[allow(clippy::disallowed_types)] "
                f"(only {sorted(ALLOWED_DISALLOWED_TYPES_FILES)} may wrap Instant)"
            )

    # Check stale legacy keys that were deleted or renamed.
    existing = {p.relative_to(root).as_posix() for p in rs_files}
    for rel in sorted(LEGACY_CEILINGS):
        if rel not in existing:
            errors.append(f"stale LEGACY_CEILINGS entry '{rel}' (remove from scripts/check_ratchets.py)")

    if not errors:
        print(
            f"ratchets OK: {len(rs_files)} Rust files | prod_loc={total_prod} | "
            f"too_many_waivers={total_waivers} | disallowed_types_files={len(ALLOWED_DISALLOWED_TYPES_FILES)}"
        )
    return errors


def main() -> int:
    errors = check_repo()
    if errors:
        print("CODE-HEALTH RATCHET FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
