set shell := ["bash", "-euo", "pipefail", "-c"]

# Full inner verification loop (required before finishing any task)
verify: fmt-check lint ratchet-check test test-paranoia test-bench tier0-check

# Fast inner verification loop using dev-opt build (no LTO, fast incremental compile)
verify-fast: fmt-check lint ratchet-check test test-paranoia test-bench tier0-fast

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

lint:
    cargo clippy --workspace --all-targets -- -D warnings

ratchet-check:
    python3 scripts/check_ratchets.py

test:
    cargo test --workspace

test-paranoia:
    cargo test --workspace --features edt-solver-cli/paranoia

test-bench:
    python3 -m unittest benchmarks/test_bench.py
    python3 -m unittest benchmarks/test_modal_run.py
    python3 -m unittest scripts/test_replay_counterfactual.py

build-release:
    cargo build --release --bin edt-solver

build-dev-opt:
    cargo build --profile dev-opt --bin edt-solver

# Download and compile official MIPLIB 2017 C++ solchecker
build-solchecker:
    python3 benchmarks/bench.py build-solchecker

# Fetch MIPLIB 2017 metadata (.solu, benchmark-v2.test, collection-v1.test) and cached problems
fetch-tier1:
    python3 benchmarks/bench.py fetch --tier 1

fetch-tier2:
    python3 benchmarks/bench.py fetch --tier 2

# Inner loop: fast soundness + repeatability check on Tier 0 fixtures + random MILP fuzzing
tier0-check: build-release
    python3 benchmarks/bench.py run --tier 0 --solvers edt-solver,highs --time-limit 5 --jobs 2 --check-repeatability

# Fast inner loop using dev-opt binary (no release LTO)
tier0-fast: build-dev-opt
    SOLVER_BIN="{{justfile_directory()}}/target/dev-opt/edt-solver" python3 benchmarks/bench.py run --tier 0 --solvers edt-solver,highs --time-limit 5 --jobs 2 --check-repeatability

# Full Tier 0 comparison across all 4 solvers
bench-tier0: build-release
    python3 benchmarks/bench.py run --tier 0 --solvers edt-solver,cbc,scip,highs --time-limit 10 --jobs 2

# Middle loop: Tier 1 MIPLIB 2017 subset (20 small/medium instances, safe on 8 GB RAM with --jobs 2)
bench-tier1: build-release fetch-tier1
    python3 benchmarks/bench.py run --tier 1 --solvers edt-solver,cbc,scip,highs --time-limit 15 --jobs 2

# Outer loop: full 240 MIPLIB 2017 Benchmark set (recommended on 16+ GB RAM)
bench-tier2: build-release fetch-tier2
    python3 benchmarks/bench.py run --tier 2 --solvers edt-solver,cbc,scip,highs --time-limit 60 --jobs 4
