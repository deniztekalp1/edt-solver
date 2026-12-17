---
name: bug-bisect
description: >-
  Isolates and fixes a MIP solver correctness bug (wrong dual bound, infeasible
  primal solution, or false INFEASIBLE status) using paranoia mode, trace logs,
  and minimized regression `.mps` files.
---

# Bug Bisect

Use this whenever a solver run fails `edt-solver check`, external `solchecker`, or `.solu` bound verification.

## Steps

1. **Reproduce with a fixed seed.**
   Run `cargo run --release -- solve <file.mps> --seed 42 --threads 1 --sol-out /tmp/bad.sol --json-out /tmp/bad.json --trace-jsonl /tmp/trace.jsonl`.
2. **Inspect the instance.**
   Run `cargo run --release -- inspect <file.mps>` to check variable types, unbounded variables, and coefficient range.
3. **Get a trusted reference solution `x*`.**
   Solve the same file with `highs` or `scip` to write `/tmp/ref.sol`, and verify `/tmp/ref.sol` with `solchecker`.
4. **Run paranoia mode.**
   Run `cargo run --features paranoia -- solve <file.mps> --seed 42 --threads 1 --debug-solution /tmp/ref.sol` to catch the exact bound change or cut that cuts off `x*`.
5. **Freeze a regression fixture.**
   Create the smallest `.mps` that reproduces the bug under `tests/regressions/<short_name>.mps` and verify it fails before fixing.
6. **Fix and verify.**
   Fix the root cause, then run `just verify` and confirm all tests and `solchecker` pass.
