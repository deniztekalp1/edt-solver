#!/usr/bin/env python3
"""CI anti-slop structural linter and code-health ratchet.

Prevents architectural drift, branch/LOC creep, Option/bool state bags,
unauthorized `#[allow(...)]` escape hatches, and bypasses of `clippy.toml`
`disallowed-types` (such as raw `std::time::Instant` or `HashMap`/`HashSet`).

Global ceilings ratchet strictly downward as the codebase is simplified.
Any newly created Rust file must satisfy:
  - production LOC <= DEFAULT_MAX_PROD_LINES (1200)
  - 0 `too_many_lines` / `too_many_arguments` / `struct_excessive_bools` waivers
  - 0 `disallowed_types` waivers
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MAX_PROD_LINES = 1200

# Global downward-only ratchets across all non-test Rust source files under `crates/`.
# Tightened after Wave 1A (removed shadow_cut_pool, gpu, replay_trace; -4,304 prod LOC).
MAX_PROD_FILES = 238
MAX_TOTAL_PROD_LOC = 109_700
MAX_TOTAL_PROD_BRANCHES = 14_591
MAX_BLOATED_STRUCTS = 55  # structs with > MAX_STRUCT_FIELDS fields
MAX_OPTION_BAG_STRUCTS = 31  # structs with >= MAX_STRUCT_OPTIONS Option<...> fields
MAX_PROD_ALLOW_ATTRS = 15  # non-test #[allow(...)] attributes

MAX_STRUCT_FIELDS = 12
MAX_STRUCT_OPTIONS = 3

# Per-file legacy ceilings: (max_prod_lines, max_waivers).
LEGACY_CEILINGS: dict[str, tuple[int, int]] = {
    "crates/edt-solver-core/src/lp/dual_simplex.rs": (2300, 6),
    "crates/edt-solver-core/src/lp/lu.rs": (1400, 7),
    "crates/edt-solver-core/src/search/feas_jump.rs": (990, 4),
    "crates/edt-solver-core/src/search/types.rs": (1200, 1),
    "crates/edt-solver-core/tests/metamorphic_and_exhaustive.rs": (750, 2),
    "crates/edt-solver-mps/src/lib.rs": (650, 1),
}

# Only `budget.rs` may allow `disallowed_types` (to encapsulate `std::time::Instant`).
ALLOWED_DISALLOWED_TYPES_FILES: set[str] = {
    "crates/edt-solver-core/src/budget.rs",
}

WAIVER_RE = re.compile(r"(?:too_many_(?:lines|arguments)|struct_excessive_bools)")
BRANCH_RE = re.compile(r"\b(?:if|else|match|while|for)\b")
ALLOW_RE = re.compile(r"#!?\s*\[allow\(")
STRUCT_RE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?struct\s+(\w+)[^{;]*\{([^}]*)\}", re.S)
OPT_FIELD_RE = re.compile(r":\s*Option<")


def prod_slice(rel: str, text: str) -> str:
    if "/tests/" in rel:
        return ""
    return text.split("\nmod tests {")[0]


def prod_line_count(rel: str, lines: list[str]) -> int:
    if "/tests/" in rel:
        return len(lines)
    for idx, line in enumerate(lines):
        if line.strip() == "mod tests {":
            return idx
    return len(lines)


def count_struct_smells(prod_text: str) -> tuple[int, int]:
    bloated = 0
    opt_bags = 0
    for match in STRUCT_RE.finditer(prod_text):
        body = match.group(2)
        num_fields = sum(
            1
            for line in body.splitlines()
            if ":" in line and not line.lstrip().startswith("//")
        )
        num_opts = len(OPT_FIELD_RE.findall(body))
        if num_fields > MAX_STRUCT_FIELDS:
            bloated += 1
        if num_opts >= MAX_STRUCT_OPTIONS:
            opt_bags += 1
    return bloated, opt_bags


def check_repo(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    rs_files = sorted((root / "crates").rglob("*.rs"))
    prod_files = 0
    total_prod = 0
    total_branches = 0
    total_bloated = 0
    total_opt_bags = 0
    total_allows = 0
    total_waivers = 0

    for path in rs_files:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        prod = prod_line_count(rel, lines)

        if "/tests/" not in rel:
            prod_files += 1
            prod_text = prod_slice(rel, text)
            total_prod += prod_text.count("\n") + 1
            total_branches += len(BRANCH_RE.findall(prod_text))
            bloated, opt_bags = count_struct_smells(prod_text)
            total_bloated += bloated
            total_opt_bags += opt_bags
            total_allows += len(ALLOW_RE.findall(prod_text))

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
                f"{rel}: prod LOC {prod} exceeds ratchet ceiling {max_prod}"
            )
        if waivers > max_waivers:
            errors.append(
                f"{rel}: {waivers} complexity/bool waivers exceed ratchet ceiling {max_waivers} "
                f"(refactor into smaller functions or discriminated unions instead of adding #[allow])"
            )
        if disallowed_allows > 0 and rel not in ALLOWED_DISALLOWED_TYPES_FILES:
            errors.append(
                f"{rel}: unauthorized #[allow(clippy::disallowed_types)] "
                f"(only {sorted(ALLOWED_DISALLOWED_TYPES_FILES)} may wrap Instant)"
            )

    if prod_files > MAX_PROD_FILES:
        errors.append(f"global prod_files {prod_files} > ratchet {MAX_PROD_FILES}")
    if total_prod > MAX_TOTAL_PROD_LOC:
        errors.append(f"global prod_loc {total_prod} > ratchet {MAX_TOTAL_PROD_LOC}")
    if total_branches > MAX_TOTAL_PROD_BRANCHES:
        errors.append(f"global prod_branches {total_branches} > ratchet {MAX_TOTAL_PROD_BRANCHES}")
    if total_bloated > MAX_BLOATED_STRUCTS:
        errors.append(
            f"global bloated structs (>{MAX_STRUCT_FIELDS} fields) {total_bloated} > ratchet {MAX_BLOATED_STRUCTS}"
        )
    if total_opt_bags > MAX_OPTION_BAG_STRUCTS:
        errors.append(
            f"global Option-bag structs (>={MAX_STRUCT_OPTIONS} Options) {total_opt_bags} > ratchet {MAX_OPTION_BAG_STRUCTS}"
        )
    if total_allows > MAX_PROD_ALLOW_ATTRS:
        errors.append(f"global prod #[allow(...)] count {total_allows} > ratchet {MAX_PROD_ALLOW_ATTRS}")

    existing = {p.relative_to(root).as_posix() for p in rs_files}
    for rel in sorted(LEGACY_CEILINGS):
        if rel not in existing:
            errors.append(f"stale LEGACY_CEILINGS entry '{rel}' (remove from scripts/check_ratchets.py)")

    if not errors:
        print(
            f"ratchets OK: prod_files={prod_files}/{MAX_PROD_FILES} | "
            f"prod_loc={total_prod}/{MAX_TOTAL_PROD_LOC} | "
            f"branches={total_branches}/{MAX_TOTAL_PROD_BRANCHES} | "
            f"bloated_structs={total_bloated}/{MAX_BLOATED_STRUCTS} | "
            f"opt_bags={total_opt_bags}/{MAX_OPTION_BAG_STRUCTS} | "
            f"allows={total_allows}/{MAX_PROD_ALLOW_ATTRS} | waivers={total_waivers}"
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
