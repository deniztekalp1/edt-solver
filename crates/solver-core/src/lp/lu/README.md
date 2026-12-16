# Ordered basis solves for bound flips

A flip changes nonbasic values while the basis stays fixed. The basic correction solves B d = A Δx, including the negative identity columns for logical variables. The solver subtracts d from the basic values before exchanging columns.

## Numerical contract

* Accumulate repeated RHS contributions in flip order. Ignore stale residual scratch outside the input mask.
* Traverse L in ascending permuted order and apply every row eta in insertion order. Keep tiny values through both triangular solves.
* Each successful Forrest–Tomlin update moves at most one column to the tail. Walking the last min(updates, dimension) positions in reverse leaves an increasing prefix, even after repeated moves. Process that prefix by descending active bit.
* Return nonzero corrections in ascending basis position. Preserve the saved entering spike and clear factor scratch before reuse.

## Testing the dispatch decision

Run `cargo test --profile dev-opt -p solver-core --lib ordered_crossover -- --ignored --nocapture` to compare the two kernels. Each pair has identical input support. Independent blocks keep the update local, while linked rows spread it to the entire block. Ratios above one favor ordered traversal. Timings are diagnostic and never drive solver decisions.

The dimension and density gates are conservative heuristics. Evaluate new thresholds with both connectivity patterns, then compare fixed-work runs across problem families. Check bounds, pivot counts and refactorizations before interpreting timings. Keep the release holdout out of tuning.
