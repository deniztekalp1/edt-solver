# PR-0 shadow cut lifecycle study (`stage1_48`)

Measured on branch `pr0-shadow-cut-pool` against `main@08e3345` using `target/release/edt-solver solve --shadow-cut-pool --deterministic --lp-iteration-limit 15000 --seed 42` across all 48 models in `stage1_48` (48/48 completed, 0 errors, 0 timeouts).

## Parity verification

- Flag off (`--shadow-cut-pool` absent) versus `main`: 48/48 exact matches across `status`, `nodes`, `lp_iters`, `cuts_applied`, `primal_bound`, and `dual_bound` (0 diffs in 288 checked fields).
- Flag on (`--shadow-cut-pool` enabled) versus `main`: 48/48 exact matches across `nodes`, `lp_iters`, and `cuts_applied` (isolated clone-LP probes run inside `WorkCollect` and never touch live LP state or the global work clock).

## Answers to the 7 economic questions

| Question | Measured result (`stage1_48`) | Decision for `PR-1` through `PR-4` |
|---|---|---|
| 1. Retired and unselected reuse | 44.5% of all stored cuts reused (`20,040 / 45,012`); **52.8%** of retired LP cuts (`4,654 / 8,819`) and **42.5%** of unselected cuts (`15,386 / 36,193`); 22,998 duplicates dropped | Persistent `GlobalCutPool` retains both retired and unselected cuts and deduplicates with RHS tightening |
| 2. Reuse distance | Median `p50 = 1.0` step, median `p90 = 7.5` steps, `max = 673` steps | Set initial `pool_age_limit = 20` non-violated sweeps (captures >90% of reactivation) |
| 3. Concentration and pool size | Active models (39/48): `peak_cuts` median 451, max 6,356; `peak_nnz` median 82,005, **max 3,999,955** (hit 4M cap on `air05` and `rail507`); 80% of violations come from median 66 cuts, 95% from median 100 cuts | Enforce BOTH `max_pool_cuts = 8_192` and `max_pool_nnz = 2_000_000`, plus per-cut density cap or utility-per-nonzero eviction so 20k-nnz GMI rows cannot crowd out sparse cuts |
| 4. Violations by depth | Root 90.5% hit (`mean_max_eff = 0.101`), `depth_1_2` 82.4% (`0.257`), `depth_3_6` 43.6% (`0.149`), `depth_7_12` 18.6% (`0.116`), `depth_13_plus` 62.4% (`0.118`); 14 of 16 models entering the tree hit violated cuts | Drive `PR-4A` pool scanning by recent violation yield rather than only a shallow depth cap (`app1-1` and `gmu-35-40` keep hitting at depth 13+, while `gen-ip002` hits only 4/232 and backs off) |
| 5. Reuse by family | `clique` 62.7% (`mean_nnz = 13.0`), `cmir` 58.9% (`10.0`, `mean_eff = 0.158`), `zero_half` 47.8% (`14.2`), `implied_bound` 47.0% (`4.2`, `0.123`), `knapsack_cover` 36.8% (`8.2`, `0.151`), `gmi` 23.7% (`1,628.4`, `0.043`) | Dense GMI rows contribute >95% of pool nonzeros with 2.5x lower reuse and 3.7x lower efficacy than `cmir`; weight pool retention by `utility / nnz` |
| 6. Scanning cost | 2,921 vertices and 564.6M nonzeros scanned in **0.677s total** (**0.41%** of 166.95s solve wall time) | Full linear scan is cheap; skip sparse indexing in `PR-1` and `PR-4A` |
| 7. Realized bound gain and LP epoch churn | **70.1%** of isolated clone-LP probes (`258 / 368`) gained strict dual bound (median 57.5 LP iters); simulated tree purge triggers stayed nearly flat across LP ages `{2: 3558, 4: 3319, 8: 3139, 16: 2984}` | Realized bound gain confirms violation translates into objective progress (`mas74` 29/29 probes gained up to 43.09 in 9.7 iters; `pg` 13/13 up to 99.3; `50v-10` 12/12 up to 3.69); flat trigger counts confirm `PR-3B` must enforce minimum node spacing and cost-vs-fallback gating rather than relying on `lp_age` alone |

## Per-model outliers explaining the aggregates

- **Nonzero ceiling hits:** `rail507` stored only 178 cuts yet consumed 3,980,484 nonzeros (22,362 nnz per cut, 207 cap-dropped). `air05` stored 731 cuts and hit 3,999,955 nonzeros (765 cap-dropped).
- **Deep-tree hits (`depth_13_plus`):** `app1-1` (85/85 vertices, 37,019 violations), `gmu-35-40` (465/465 vertices, 4,309 violations), and `neos-2657525-crna` (278/289 vertices, 753 violations) accounted for 99.8% of `depth_13_plus` violations.
- **Largest isolated probe dual-bound gains:** `leo1` (6/8 probes gained, max gain `1.435e5`, 26.1 iters), `sp97ar` (3/7, `3.246e4`, 40.7 iters), `pg` (13/13, `99.3`, 125.9 iters), `mas74` (29/29, `43.09`, 9.7 iters), `gmu-35-40` (7/32, `9.595`, 35.1 iters), `blp-ar98` (11/11, `7.055`, 68.6 iters), `neos-1445765` (17/17, `4.326`, 77.5 iters), `50v-10` (12/12, `3.687`, 71.8 iters).

## Artifacts

- Runner: `benchmarks/studies/shadow_cut_pool/run_study.py`
- Per-instance CSV: `benchmarks/studies/shadow_cut_pool/data/shadow_stage1_48.csv`
- Raw JSON and aggregate summary: `benchmarks/studies/shadow_cut_pool/data/shadow_stage1_48_raw.json`, `benchmarks/studies/shadow_cut_pool/data/shadow_stage1_48_summary.json`
