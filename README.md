# edt-solver

`edt-solver` is an open-source Mixed-Integer Linear Programming (MILP) solver in Rust with automated solution verification and MIPLIB 2017 benchmark scripts.

## Toolchain

This workspace uses Rust `1.100.1` with Rust edition `2024`. The file `rust-toolchain.toml` pins the version and installs the `rustfmt` and `clippy` components.

## Layout

The repository separates solver internals, file parsing, solution checking, CLI entry points, and benchmark scripts:

- `crates/edt-solver-core`: strongly typed indices (`ColIdx`, `RowIdx`, `NodeId`), MILP IR, LP and branch-and-bound engines, `--features paranoia` debug-solution checks, and JSON telemetry.
- `crates/edt-solver-mps`: streaming `.mps` and `.mps.gz` parser.
- `crates/edt-solver-verify`: independent `.sol` and MIPLIB `.solu` checker.
- `crates/edt-solver-cli`: `edt-solver` binary with the `solve`, `inspect`, `check`, `lp`, and `gpu-bench` subcommands.
- `benchmarks/`: MIPLIB 2017 manifests (`tier1_dev20`, `tier2_benchmark240`, `tier3_holdout100`), `miplib2017-v38.solu`, `solchecker` build script, and multi-solver runner for `edt-solver`, `cbc`, `scip`, and `highs`.
- `AGENTS.md` and `.agents/skills/`: repository rules and verification procedures.

## CLI reference

Run `cargo run --release --bin edt-solver -- <subcommand> --help` to list every flag for a subcommand.

### Subcommands

| Subcommand | Purpose |
| :--- | :--- |
| `edt-solver solve <MPS>` | Solve a MILP in `.mps` or `.mps.gz` format. |
| `edt-solver inspect <MPS>` | Print problem dimensions and coefficient conditioning. Pass `--json` for JSON output. |
| `edt-solver check <MPS> <SOL>` | Verify a `.sol` file against an `.mps` or `.mps.gz` model. Pass `--json` for JSON output. |
| `edt-solver lp <MPS>` | Solve only the continuous LP relaxation. |
| `edt-solver gpu-bench <MPS>` | Benchmark batched primal Feasibility Jump on Apple Metal GPU or the CPU reference backend. |

### Key flags

`edt-solver solve <MPS>` accepts these flags:

- `--time-limit <SECONDS>`: finite non-negative wall-clock limit in seconds. The default is `60`. The solver ignores this limit when you pass `--deterministic`.
- `--threads <N>`: worker thread count. The default is `1`.
- `--seed <U64>`: RNG seed for repeatable runs. The default is `42`.
- `--deterministic`: disable wall-clock branching so the solver stops only on deterministic limits.
- `--node-limit <N>`, `--lp-iteration-limit <N>`, and `--work-limit <N>`: deterministic node, LP iteration, and work-unit limits.
- `--lp-method <METHOD>`: root LP algorithm. Accepted values are `auto`, `dual`, and `barrier`. The default is `auto`.
- `--disable <CSV>`: comma-separated solver components to disable during ablations.
- `--sol-out <PATH>`, `--json-out <PATH>`, and `--trace-jsonl <PATH>`: write `.sol`, JSON stats, and JSONL trace files.
- `--debug-solution <PATH>`: check a reference `.sol` file during solve under `--features paranoia`.
- `--gpu`, `--presolve-only`, and `--quiet`: enable the pre-search GPU primal epoch, stop after presolve, or suppress stdout progress lines.

`edt-solver lp <MPS>` accepts these flags:

- `--time-limit <SECONDS>`: finite non-negative wall-clock limit in seconds. The default is `30`.
- `--seed <U64>`: RNG seed. The default is `42`.
- `--lp-method <METHOD>`: LP algorithm (`auto`, `dual`, or `barrier`). The default is `auto`.

`edt-solver gpu-bench <MPS>` accepts these flags:

- `--trajectories <N>`: parallel seeded trajectories per batch. The default is `256`.
- `--steps <N>`: local-search steps per trajectory. The default is `120`.
- `--seed <U64>`: RNG seed. The default is `42`.
- `--backend <BACKEND>`: execution backend (`auto`, `gpu`, or `cpu`). The default is `auto`.
- `--json`: emit machine-readable JSON output.
- `--sol-out <PATH>`: write the best verified primal solution in `.sol` format.

### Exit codes

The `edt-solver` binary returns these exit codes:

| Code | Meaning |
| :--- | :--- |
| `0` | Optimal, infeasible, or unbounded proven, or `inspect`, `check`, or `gpu-bench` succeeded. |
| `2` | Time, node, LP iteration, or work limit reached without proving optimality. |
| `3` | Solver terminated with `Unknown` status. |
| `10` | Verification failure, parse error, numerical LP failure, or I/O error. |

## Quickstart

Run these commands from the repository root:

```bash
# Run format check, clippy, code-health check, unit and paranoia tests, bench tests, and Tier 0 check
just verify

# Download and compile the MIPLIB 2017 C++ solchecker
just build-solchecker

# Run Tier 0 across edt-solver, CBC, SCIP, and HiGHS
just bench-tier0

# Fetch and run Tier 1 (20 MIPLIB 2017 instances)
just bench-tier1
```

## License

This project is dual-licensed under the MIT License (`LICENSE-MIT`) or the Apache License, Version 2.0 (`LICENSE-APACHE`), at your option.
