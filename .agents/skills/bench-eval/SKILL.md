---
name: bench-eval
description: >-
  Runs Tier 0, Tier 1, or Tier 2 MIP benchmarks comparing our Rust solver against
  pinned open-source baselines (HiGHS, SCIP, CBC), checks every answer with
  MIPLIB's solchecker, and reports shifted geometric mean metrics.
---

# Benchmark Eval

## Rules

- Never compare runs with different time limits, thread counts, or seeds.
- Every primal solution must pass external `solchecker` (when built) and `edt-solver check`.
- Every dual bound and status must match the `.solu` reference file.
- On Tier 1 and Tier 2, run single-threaded (`--threads 1`) per solver for repeatable baselines.

## Commands

- Inner loop (< 20s): `just bench-tier0`
- Middle loop (2–4 min on M2): `just bench-tier1`
- Outer loop (240 MIPLIB problems, run on 16+ GB machine): `just bench-tier2`

## What to Report

Always print a single table with:
- Solver & version
- Problems run / Solved / Correctness failures (must be 0)
- Shifted geometric mean of wall time (`shift = 10s`)
- Mean relative gap on unsolved problems
