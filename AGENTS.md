# Repository Rules (`AGENTS.md`)

This repository is an open-source Rust MIP solver built around automated verification.

## Hard Rules

1. **Keep crates separate.**
   - `crates/edt-solver-core`: problem IR, indices, solver algorithms, telemetry.
   - `crates/edt-solver-mps`: `.mps` / `.mps.gz` parsing only.
   - `crates/edt-solver-verify`: independent `.sol` and `.solu` verification only.
   - `crates/edt-solver-cli`: CLI flags, exit codes, and file I/O only.
2. **Keep runs repeatable.**
   - Never use `std::collections::HashMap` or `HashSet` (enforced by `clippy.toml`).
   - Always pass explicit RNG seeds. Never branch on wall-clock time except for checking `--time-limit`.
3. **Never weaken tests or checkers.**
   - Never edit files under `benchmarks/manifests/` or `tests/regressions/` to make a failing check pass.
   - Never loosen tolerances in `edt-solver-verify` or `solchecker`.
4. **Every correctness bug becomes a permanent test.**
   - Before fixing a wrong bound, wrong status, or infeasible solution, save a minimal failing `.mps` under `tests/regressions/` and confirm it fails first.
   - Use `--features paranoia --debug-solution <known.sol>` to catch the exact line that cuts off a valid solution.
5. **Prove it works before finishing.**
   - Run `just verify` and paste its real output before claiming a task is done.
   - Never rely on "it compiles" as proof of correctness.

## Commands

- `just verify` — full inner loop: format, clippy, unit tests, paranoia tests, Tier 0 soundness & repeatability.
- `just bench-tier0` — run `edt-solver`, `highs`, `scip`, `cbc` on Tier 0 synthetic + regression fixtures.
- `just bench-tier1` — run Tier 1 MIPLIB 2017 subset (20–25 problems) and write a comparison table.
- `just build-solchecker` — download and compile MIPLIB 2017's official C++ `solchecker`.
