#!/usr/bin/env python3
"""CI anti-slop structural linter and code-health telemetry reporter.

Hard CI gates (must always pass):
  - 0 non-test `#[allow(...)]` attributes
  - 0 complexity/bool waivers (`too_many_lines`, `too_many_arguments`,
    `struct_excessive_bools`, `cognitive_complexity`) in `#[allow]` or `#[expect]`
  - 0 unauthorized `disallowed_types` suppressions outside `budget.rs`
  - Per-file production LOC <= DEFAULT_MAX_PROD_LINES (1200)

Review-based structural telemetry (printed on every run, not hard-capped at zero headroom
so legitimate mathematical additions and bug fixes are not forced into positional arrays
or artificial file packing):
  - prod_files, prod_loc, branches, files_ge_1000, bloated_structs (>12 fields),
    opt_bags (>=3 Option<...> fields)
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MAX_PROD_LINES = 1200
LARGE_FILE_WARN_LINES = 1000

MAX_PROD_ALLOW_ATTRS = 0  # non-test #[allow(...)] attributes
MAX_STRUCT_FIELDS = 12
MAX_STRUCT_OPTIONS = 3

# Per-file legacy ceilings: (max_prod_lines, max_waivers). Empty: all files satisfy default caps.
LEGACY_CEILINGS: dict[str, tuple[int, int]] = {}

# Only `budget.rs` may suppress `disallowed_types` (to encapsulate `std::time::Instant`).
ALLOWED_DISALLOWED_TYPES_FILES: set[str] = {
    "crates/edt-solver-core/src/budget.rs",
}

# Strict cross-subsystem dependency DAG inside `crates/edt-solver-core/src/`.
CORE_SUBSYSTEM_ALLOWED_DEPS: dict[str, set[str]] = {
    "lp": set(),
    "presolve": set(),
    "cuts": {"lp", "presolve"},
    "search": {"lp", "presolve", "cuts"},
}

SEARCH_LEAF_FORBIDDEN_IMPORTS: dict[str, tuple[str, ...]] = {
    "crates/edt-solver-core/src/search/types.rs": ("crate::search::",),
    "crates/edt-solver-core/src/search/leaf.rs": (
        "crate::search::root",
        "crate::search::worker",
        "crate::search::parallel_pool",
        "crate::search::tree_state",
        "crate::search::telemetry",
    ),
}

CRATE_REF_RE = re.compile(r"\bcrate::([a-z0-9_]+(?:::[a-z0-9_]+)?)")
TOGGLE_BLOCK_RE = re.compile(r"define_components!\s*\{(.*?)\}", re.S)
TOGGLE_ENTRY_RE = re.compile(r"^\s*(\w+)\s*=>\s*\(\"([^\"]+)\"", re.M)

WAIVER_RE = re.compile(r"(?:too_many_(?:lines|arguments)|struct_excessive_bools|cognitive_complexity)")
BRANCH_RE = re.compile(r"\b(?:if|else|match|while|for)\b")
ALLOW_RE = re.compile(r"#!?\s*\[allow\(")
SUPPRESS_ATTR_RE = re.compile(r"#!?\s*\[(?:allow|expect)\(([^]]*)\)\]", re.S)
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
    files_ge_1000 = 0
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
            if prod >= LARGE_FILE_WARN_LINES:
                files_ge_1000 += 1
            prod_text = prod_slice(rel, text)
            total_prod += prod_text.count("\n") + 1
            total_branches += len(BRANCH_RE.findall(prod_text))
            bloated, opt_bags = count_struct_smells(prod_text)
            total_bloated += bloated
            total_opt_bags += opt_bags
            total_allows += len(ALLOW_RE.findall(prod_text))

        suppress_bodies = [m.group(1) for m in SUPPRESS_ATTR_RE.finditer(text)]
        waivers = sum(len(WAIVER_RE.findall(body)) for body in suppress_bodies)
        total_waivers += waivers

        disallowed_allows = sum(
            1 for body in suppress_bodies if "disallowed_types" in body
        )

        max_prod, max_waivers = LEGACY_CEILINGS.get(rel, (DEFAULT_MAX_PROD_LINES, 0))
        if prod > max_prod:
            errors.append(
                f"{rel}: prod LOC {prod} exceeds per-file ceiling {max_prod}"
            )
        if waivers > max_waivers:
            errors.append(
                f"{rel}: {waivers} complexity/bool waivers exceed ceiling {max_waivers} "
                f"(refactor into smaller functions or discriminated unions instead of suppressing lints)"
            )
        if disallowed_allows > 0 and rel not in ALLOWED_DISALLOWED_TYPES_FILES:
            errors.append(
                f"{rel}: unauthorized disallowed_types suppression "
                f"(only {sorted(ALLOWED_DISALLOWED_TYPES_FILES)} may wrap Instant)"
            )

    if total_allows > MAX_PROD_ALLOW_ATTRS:
        errors.append(f"global prod #[allow(...)] count {total_allows} > {MAX_PROD_ALLOW_ATTRS}")

    existing = {p.relative_to(root).as_posix() for p in rs_files}
    for rel in sorted(LEGACY_CEILINGS):
        if rel not in existing:
            errors.append(f"stale LEGACY_CEILINGS entry '{rel}' (remove from scripts/check_ratchets.py)")

    errors.extend(check_core_dag_and_leaves(root))
    errors.extend(check_toggle_liveness(root, rs_files))

    if not errors:
        print(
            f"ratchets OK: allows={total_allows}/{MAX_PROD_ALLOW_ATTRS} | waivers={total_waivers} | "
            f"telemetry: prod_files={prod_files} | prod_loc={total_prod} | "
            f"branches={total_branches} | files>=1000={files_ge_1000} | "
            f"bloated_structs={total_bloated} | opt_bags={total_opt_bags}"
        )
    return errors


def check_core_dag_and_leaves(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    core_src = root / "crates/edt-solver-core/src"
    if not core_src.is_dir():
        return errors
    for path in sorted(core_src.rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        prod_text = prod_slice(rel, path.read_text(encoding="utf-8"))
        sub_rel = path.relative_to(core_src)
        top = sub_rel.parts[0] if len(sub_rel.parts) > 1 else ""
        if top in CORE_SUBSYSTEM_ALLOWED_DEPS:
            allowed = CORE_SUBSYSTEM_ALLOWED_DEPS[top]
            for match in CRATE_REF_RE.finditer(prod_text):
                target_top = match.group(1).split("::")[0]
                if target_top in CORE_SUBSYSTEM_ALLOWED_DEPS and target_top != top and target_top not in allowed:
                    errors.append(
                        f"{rel}: forbidden cross-subsystem edge '{top} -> {target_top}' "
                        f"(via crate::{match.group(1)}; allowed: {sorted(allowed)})"
                    )
        if rel in SEARCH_LEAF_FORBIDDEN_IMPORTS:
            for forbidden in SEARCH_LEAF_FORBIDDEN_IMPORTS[rel]:
                if forbidden in prod_text:
                    errors.append(
                        f"{rel}: forbidden upward search import '{forbidden}' in leaf module"
                    )
    return errors


def check_toggle_liveness(root: pathlib.Path, rs_files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    toggles_path = root / "crates/edt-solver-core/src/toggles.rs"
    if not toggles_path.is_file():
        return errors
    toggles_text = toggles_path.read_text(encoding="utf-8")
    block = TOGGLE_BLOCK_RE.search(toggles_text)
    if not block:
        return errors
    entries = TOGGLE_ENTRY_RE.findall(block.group(1))
    prod_corpus: list[str] = []
    test_corpus: list[str] = []
    for path in rs_files:
        rel = path.relative_to(root).as_posix()
        txt = path.read_text(encoding="utf-8")
        if "/tests/" in rel:
            test_corpus.append(txt)
        else:
            parts = txt.split("\nmod tests {")
            if rel != "crates/edt-solver-core/src/toggles.rs":
                prod_corpus.append(parts[0])
            if len(parts) > 1:
                test_corpus.append(parts[1])
    all_prod = "\n".join(prod_corpus)
    all_test = "\n".join(test_corpus)
    for variant, name in entries:
        if f"Component::{variant}" not in all_prod:
            errors.append(f"toggles.rs: Component::{variant} has zero production references")
        if f"Component::{variant}" not in all_test and f'"{name}"' not in all_test:
            errors.append(f"toggles.rs: Component::{variant} ('{name}') has zero test references")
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
