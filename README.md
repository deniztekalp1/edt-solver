# solver

An open-source Mixed-Integer Linear Programming (MILP) solver written in Rust, built around an automated verification and MIPLIB 2017 benchmark loop.

## Layout

- `crates/solver-core` — strongly-typed indices (`ColIdx`, `RowIdx`, `NodeId`), MILP IR, solver engine, `--features paranoia` debug-solution checks, JSON telemetry.
- `crates/solver-mps` — streaming `.mps` and `.mps.gz` parser.
- `crates/solver-verify` — independent `.sol` and MIPLIB `.solu` checker.
- `crates/solver-cli` — `solver` binary (`solve`, `inspect`, `check`).
- `benchmarks/` — MIPLIB 2017 manifests (`tier1_dev20`, `tier2_benchmark240`, `tier3_holdout100`), official `miplib2017-v38.solu`, `solchecker` builder, and multi-solver benchmark runner (`solver`, `cbc`, `scip`, `highs`).
- `AGENTS.md` & `.agents/skills/` — repo rules and verification playbooks.

## Quickstart

```bash
# Run full inner verification loop (fmt, clippy, unit + paranoia tests, Tier 0)
just verify

# Build MIPLIB 2017 official C++ solchecker
just build-solchecker

# Run Tier 0 comparison across solver, CBC, SCIP, and HiGHS
just bench-tier0

# Fetch and run Tier 1 (20 MIPLIB 2017 Benchmark problems)
just bench-tier1
```
