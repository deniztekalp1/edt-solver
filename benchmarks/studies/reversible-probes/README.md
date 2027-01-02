# Reversible simplex probes in strong branching

Study base 4c54c0b1df87b72ce9755d31f67ef9f9f617cf7a. The accompanying serial session is a prototype. Keep the current defaults. The strongest evidence favors extending checkpoint coverage when many siblings would otherwise rebuild the same large factor. There is little room in the current small-factor restore loop.

## What can be reused

Sibling bound changes leave the columns of the parent's basis matrix unchanged. The initial LU can serve all those solves. Each child's simplex pivots then change the basis. Discarding those changes by restoring saved data avoids performing inverse floating-point operations. This applies across model families with a common matrix. Its value depends on how often the factor would be rebuilt, the number of actual LP probes after propagation, and the cost of their pivots.

In crates/solver-core/src/lp/probe.rs the existing checkpoint can first refactor an invalid, mismatched or heavily updated basis. Above 80,000 LU nonzeros the code declines to store it. Below the cutoff the saved factor includes scratch. Restoration uses factor epoch and update count to avoid some copies, including the unchanged lower factor. A basis restore synchronizes basic bounds from the current bounds. It does not guarantee restoration of every parent field. In search/branching.rs propagation can eliminate directions before the LP, and the node budget and stagnation can end a batch early.

In the historical stage2_pillar_d1_n48.csv, strong branching ran on 33 of 48 instances and took 47.109 of 467.348 internal seconds. With fixed search work even removing all of it would give about 1.11× overall. A change in branch choices can move that estimate either way.

## Paired replay

Single thread, deterministic seed 42, dev-opt. The real solver drives the tree. Private workers replay the same bounds and iteration allowances, with rotating execution order. Worker construction and logging are outside probe timers. Instrumentation, cache effects and concurrent jobs affect timings. Paired observations share a tree, so the independent unit for generalization is at least a model family. Timings are exploratory.

Tier 1 development set plus 12 historically strong-branch-heavy cases, 12 nodes or 45,000 LP iterations. Three of 32 models made no probes. All 320 batches with recorded checkpoints were eligible. Times below omit the common 75.5 ms checkpoint step. The warm worker inherits the prepared parent and may reuse its factors.

| Method | Probe seconds | Refactors | Iterations | Different outcomes of 3,294 | Status changes |
|---|---:|---:|---:|---:|---:|
| Existing snapshot | 9.712 | 320 | 86,032 | 0 | 0 |
| Warm basis alone | 11.176 | 3,244 | 86,954 | 1,670 | 15 |
| Journal of changed U lists and links | 9.663 | 320 | 86,032 | 0 | 0 |
| Temporary product-form updates | 15.404 | 306 | 86,005 | 2,314 | 15 |

A difference includes any change in status, iterations, objective bits or optional safe dual bits. Both sets of 15 were nine optimal to iteration limit, six the other way. The journal copies dirty data from a full snapshot and falls back after refactorization. Its apparent 0.5% gain reversed in the earlier three-way run. The sparse eta implementation changes arithmetic order and adds work to subsequent forward and transpose solves. These results concern these implementations only.

Phase II took 87.78% of baseline probe time. Outcome and certificate processing took 9.94%. Factor restore alone took 0.22% and is nested inside basis loading. Of 3,294 directions, 2,614 reached optimality, two reported infeasibility and 678 reached the iteration limit. The last group consumed 55.2% of probe time. Limited results can still help rank candidates. Treating that time as recoverable would overstate savings.

## Large factors

Eight targeted cases, three nodes or 30,000 iterations. Six made probes, all above the existing cutoff. Both columns include common parent preparation and the second includes extra checkpoint capture. These are component times. The forced worker used the prepared parent, with no new memory guard.

| Instance | Directions | Current seconds | Forced seconds | Refactors before / after |
|---|---:|---:|---:|---:|
| chromaticindex512-7 | 30 | 0.523 | 0.105 | 27 / 0 |
| neos-4300652-rahue | 30 | 1.289 | 0.949 | 33 / 6 |
| neos-4722843-widden | 28 | 1.970 | 1.310 | 25 / 0 |
| neos-950242 | 22 | 1.822 | 1.664 | 19 / 0 |
| rd-rplusc-21 | 28 | 0.935 | 0.636 | 27 / 2 |
| sorrell3 | 24 | 4.167 | 3.881 | 21 / 0 |
| Total | 162 | 10.706 | 8.546 | 152 / 8 |

The measured reduction was 20.2%. No probe status changed. There were 23 differing outcomes and 6,223 versus 6,209 iterations. The largest absolute objective difference divided by max(1, absolute reference objective) on 74 jointly optimal directions was 1.44e-16 or less. There were 87 limited and one infeasible direction. Status agreement alone cannot certify correctness.

## Search experiments

The serial ProbeSession clones a private solver once per batch, owns the checkpoint, binds the parent basis and returns outcomes and telemetry. Parallel workers retain their old behavior. The unit test exercises interrupted and infeasible children, sibling repeatability and parent preservation. Running baseline, session, session, baseline on each Tier 1 case gave 9 of 20 faster, median per-case wall ratio 1.005. Summed per-case mean times fell from 44.83 to 38.16 seconds, driven by eil33-2 alone (10.87 to 3.78). Excluding it gives 33.96 to 34.38. Seven cases changed LP iteration count and mas76 changed dual bound from 38963.36905749751 to 38963.36905055862. Status, nodes and primal bounds agreed. Repeated runs within variants agreed on the checked non-time fields. Isolation changes the state available to later solves. Avoid assuming identical search trajectories.

A separate one-line cutoff trial (80k versus 320k) alternated ABBA and BAAB on three cases selected after positive replay results. All runs stopped at three nodes. Summing each model's two-run mean gives the following.

| Metric | 80k | 320k |
|---|---:|---:|
| Strong branching seconds | 3.541 | 2.265 |
| Process CPU seconds | 73.629 | 71.710 |
| Solver wall seconds | 74.328 | 71.917 |
| Total LP refactorizations | 927 | 844 |

Median wall ratio was 0.984. Peak RSS from macOS wait4 averaged 335 to 318 MiB on rd-rplusc-21, 415 to 411 MiB on widden, 267 to 264 MiB on rahue. Process peaks can occur outside probes. These noisy samples cannot establish incremental snapshot memory cost. Status, primal and dual bounds and nodes matched, with widden changing from 27,298 to 27,287 iterations. The three cases are mechanism checks, with no claim about full solve time or an optimal threshold.

## Independent checks and decision

The synthetic test uses B(x+y)=B(1/2), unit box bounds and objective sum(x+2y). B is identity, block bidiagonal or a long bidiagonal chain. Fixing k of the x variables to zero gives optimum (m+k)/2. All four paths passed 584 directions each, with objective error below 1e-7 and reported safe bounds at most optimum plus 1e-8. Sizes range from 64 to 41,000. Repeated directions and simple transformed columns limit this check. Dense fill, near-singularity and independent MIP proofs remain open.

The session passed just verify including paranoia and solver Tier 0 (30/30), using release LTO off and 16 codegen units. HiGHS reported an informational discrepancy on near_parallel_rows. The replay and cutoff patches were built and exercised separately.

1. Define the session contract independently of storage. Pin model, scaling, basis and factor generations. Keep bounds, perturbations, pricing state, adaptive counters and cancellation local. Separate rank-only results from certified bounds and infeasibility proofs. Check sibling order, interrupted refactors, stale generation rejection and worker isolation.
2. Measure allocated capacity including scratch and concurrent workers. Reuse worker buffers and defer capture until a direction survives propagation. Decide deterministically from remaining candidates, factor build work and a shared byte budget. Retain warm-basis fallback. Log actual capture, restore, refactors avoided, consumed pivots, memory and fallback reason. Avoid timing-driven decisions.
3. Separately replay progressive pivot budgets on limited directions. Compare branch rankings with deeper solves and measure downstream node growth. Keep partial scores out of pruning and reliable pseudocost updates.
4. Freeze policies before using held-out families. Include small, large, low-reuse and zero-probe controls. Pair runs on an idle machine across seeds and thread counts. Report family-level intervals, slowdowns, peak bytes, checked solutions, proof status, solved counts and primal-dual integral at fixed time as well as work. Reject any unsound proof. Require a reproducible overall gain before enabling a policy.

## Reproduction

Use fresh checkouts at the base commit for each patch, applying one at a time with git apply. The session patch is also available as a commit in the local archive. Build with cargo build --offline --profile dev-opt --bin solver and copy target/dev-opt/solver into a common clean base checkout under the names below. Set repo to an absolute checkout containing benchmarks/cache/instances and set kit to this study directory. Start in a clean run directory at the base checkout root with no old trial outputs.

```sh
# Unmodified baseline, replay.patch as matrix, large.patch as large,
# session.patch as session-bin, cap.patch as cap-bin
export repo kit
BIN=./matrix OUT=matrix-runs python3 "$kit/run.py"
sh "$kit/large.sh"
python3 "$kit/session_ab.py"
python3 "$kit/cap.py" > cap.jsonl
python3 "$kit/analyze.py" matrix-runs/0 all
python3 "$kit/analyze.py" large-runs/0
python3 "$kit/analyze_trials.py"
# From the replay checkout
cargo test --profile dev-opt --offline -p solver-core --lib synthetic_probes -- --ignored --nocapture
# From the session checkout
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 just verify
```

In matrix-runs.csv modes 0 through 3 follow the replay table. Capture is a common preparation charge in combined_s even for the warm counterfactual. In large-runs.csv mode 1 is forced capture. In ab.csv and cap-ab.csv A is baseline and B is the trial. The repeat column flags within-engine differences. The raw archive includes the earlier three-way pilot under runs, separate from the primary matrix. Shadow JSON wall times include replay overhead and should never be used as production timings.

Trace records use seconds. C records common capture, depth and stored nonzeros. B records extra capture and nonzeros. P records sequence, mode, elapsed, preparation, loading, primal update including phase I, phase II, outcome, refactor count, factor time, restore time, iterations, status, exact agreement, status agreement, dimension, column count and snapshot nonzeros. D records sequence, mode, reference and trial statuses, objectives, safe bounds and reference iterations.
