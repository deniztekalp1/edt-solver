---
name: factory-mode
description: >-
  Main engineering router for this MIP solver repository, modeled on pstack's
  /poteto-mode. Use before starting any non-trivial feature, bug fix, refactor,
  or benchmark run to enforce inspect-first and prove-it-works checklists.
---

# Factory Mode

Pick the matching playbook, copy its steps into your checklist, and do not finish until you show real command output proving the work.

## Core Rules

- **Read first.** Inspect the affected crate and existing tests before proposing edits.
- **Push fixes into code.** If a bug can be prevented by a type, lint, or regression `.mps`, add that check—not just a comment.
- **Prove it works.** Run `just verify` (and Tier 1 when touching solver speed or bounds) and show the actual output.

## Playbooks

### 1. Feature (new solver stage, presolve rule, cut, or CLI flag)
1. Read the target crate and related tests.
2. State the exact mathematical invariant and what could go wrong.
3. Add a failing unit test or Tier 0 `.mps` test first.
4. Implement the change with zero `unsafe`, `unwrap`, or non-deterministic maps.
5. Run `just verify` (includes `--features paranoia`).
6. If solver bounds or speed changed, run `just bench-tier1` and report the diff vs. `main`.

### 2. Bug Fix (wrong bound, infeasible solution, crash)
1. Follow the `bug-bisect` skill: reproduce first with a fixed seed.
2. Run with `--features paranoia --debug-solution <known.sol>` and `--trace-jsonl`.
3. Shrink the failing problem into `tests/regressions/` and verify it fails.
4. Fix the root cause, not the symptom.
5. Run `just verify` and confirm the new regression test passes.

### 3. Performance Work
1. Capture a clean baseline first (`just bench-tier1`).
2. Measure where time goes (`stats.json` phase timings or profiler)—do not guess.
3. Make one focused change at a time.
4. Re-run `just verify` (100% soundness) and `just bench-tier1` (compare SGM time, nodes, and LP pivots).
5. Discard the change if soundness breaks or SGM gets worse.

### 4. Investigation (read-only)
1. Read code, `edt-solver inspect`, and `trace.jsonl` without editing source files.
2. Report exact file paths, line numbers, and measured numbers.
