# Parallel Mathematical Discovery Track — Report

Baseline commit: `43f16e6` | Date: `2026-12-16` | Oracle: HiGHS 1.16.1 (single-threaded, `seed=42`)  
All recognizers inspect **only** matrix sparsity, row/column signs, bounds, and integrality flags (**zero instance-name hardcoding**).

---

## Executive Promotion Recommendations

| Discovery Study | Script | Recommendation | Registry Status | Key Measured Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Study 1: Mixing-Set & Multi-Period Flow-Aggregation** | [mixing_and_flow.py](mixing_and_flow.py) | **STRONG GO** (promote to Rust) | `prototyped` | **10/22** Tier 2 instances improved (**2.73%–99.64%** root gap closed: `tr12-30` 99.64%, `exp-1-500-5-5` 93.18%, `beasleyC3` 45.17%, `lotsize` 39.20%, `sp150x300d` 37.25%, `neos-3627168-kasai` 12.97%, `dws008-01` 5.51%, `unitcal_7` 5.06%, `mc11` 3.06%, `b1c1s1` 2.73%); **100%** gap closed on 5/7 synthetic benchmarks; `<0.5 ms` median absent fallback; **0** invalid cuts. |
| **Study 2: Conflict-Clique Capacity & Disjunctive Proofs** | [packing_capacity.py](packing_capacity.py) | **SPLIT: TARGETED GO (Big-M Disjunctive Queyranne + 3-Cycle + 1D Window Capacity) / NO-GO (Standalone Binary Pigeonhole Clique-Cover Prover)** | `prototyped` | Big-M disjunctive precedence transfers cleanly: `neos-3046615-murg` **96.64%** gap closed (`0.0` max viol), unseen `timtab1` **15.80%** gap closed (`0.26 ms` det, `0.42 ms` sep), synthetic scheduling **95.4%–98.2%** gap closed + LP-free infeasibility proof. Conversely, standalone binary pigeonhole/conflict-clique proved **0/4** real infeasible Tier 2 models and gave **0.00%** LP gain on assignment/coloring/nurse-scheduling models while costing `144–677 ms` on dense conflict graphs. |

---

## Study 1: Mixing-Set & Multi-Period Flow-Aggregation Inequalities

### 5-Question Generalization Gate

1. **General mathematical property exploited**
   - **Direct Mixing / Star Sets** (Günlük & Pochet 2001; Atamtürk, Nemhauser & Savelsbergh 2000): Constraints $s + a_k y_k \ge b_k$ ($s \ge 0$, $y_k \in \mathbb{Z}$ or $\{0,1\}$) sharing a bounded continuous variable $s$ admit exact Type I & Type II mixing inequalities (and binary star facets for heterogeneous $a_k$) giving the full convex hull in $O(K \log K)$.
   - **Multi-Period Inventory / Flow-Balance Chain Aggregation**: Telescoping equality chains $s_{t-1} - b_{t-1} + x_t - s_t + b_t = d_t$ linked to 1-hop, 2-hop transitive, or multi-variable fixed-charge VUBs ($x_t \le M_t y_t$) aggregate over contiguous windows $[t_1, t_2]$ into single-node demand inequalities $s_{t_1-1} + b_{t_2} + \sum_{t=t_1}^{t_2} x_t \ge D_{t_1,t_2}$, from which we separate:
     - Exact $(\ell, S)$ / Wagner-Whitin inequalities (Barany, Van Roy & Wolsey 1984) for both pure-forward and backlogging chains;
     - Constant-capacity cumulative mixing inequalities on $s_{t_1-1} + C \sum_{\tau=t_1}^{t_2} y_\tau \ge D_{t_1,t_2}$ (Günlük & Pochet 2001, Type I & II);
     - Lifted supply-side & demand-side Single-Node Flow-Cover (SNFC) inequalities (Padberg, Van Roy & Wolsey 1985).

2. **Independent synthesis & mathematical validity verification**  
   Seven independent synthetic MIPs (mixing sets, uncapacitated/capacitated lot-sizing, and backlogging lot-sizing) were solved with HiGHS and every generated cut was checked against **201–701 feasible integer points + the exact MIP optimal solution** (**0 violations** $>10^{-5}$):

   | Synthetic Instance | LP Before | LP After | MIP Opt | Gap Closed | Cuts | Feas Pts Checked | Det (ms) | Sep (ms) | Active Families |
   | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
   | `synth_mixing_1` | 31.39 | 32.69 | 32.69 | **100.00%** | 2 | 701 | 0.05 | 0.12 | `direct_mixing_type1`, `type2` |
   | `synth_mixing_2` | 55.60 | 56.73 | 56.73 | **100.00%** | 1 | 701 | 0.05 | 0.11 | `direct_mixing_type2` |
   | `synth_ls_uncap_1` | 1121.54 | 2153.95 | 2153.95 | **100.00%** | 191 | 201 | 0.17 | 3.37 | `chain_ls_forward`, `chain_mixing_type1`, `sn_flow_cover_leq` |
   | `synth_ls_cap_1` | 1984.08 | 2281.94 | 2281.94 | **100.00%** | 154 | 201 | 0.15 | 4.46 | `chain_ls_forward`, `chain_mixing_type1/2`, `sn_flow_cover_leq` |
   | `synth_ls_cap_2` | 2481.36 | 2916.85 | 2916.85 | **100.00%** | 154 | 201 | 0.16 | 7.00 | `chain_ls_forward`, `chain_mixing_type1/2`, `sn_flow_cover_leq` |
   | `synth_ls_backlog_1` | 845.17 | 1588.62 | 1624.94 | **95.34%** | 153 | 201 | 0.13 | 2.50 | `chain_ls_forward`, `chain_ls_backlog` |
   | `synth_ls_backlog_cap` | 1865.54 | 2032.33 | 2108.68 | **68.60%** | 20 | 201 | 0.14 | 1.17 | `chain_ls_forward`, `chain_ls_backlog` |

3. **Cheap runtime detection**
   - Single $O(\text{nnz})$ pass: index 2-variable `(cont, int)` rows for direct mixing/star groups; extract 1-hop/2-hop/multi-var VUBs; identify continuous nonnegative link variables with exact equality-row degree 2 and equal-magnitude opposite signs, collapsing parallel links (inventory + backlog) and tracing degree-$\le 2$ chains.
   - Across 176/240 cached Tier 2 instances ($<2\text{ MB}$): detected **9** direct mixing-group models, **16** telescoping flow-chain models, and **37** single-node VUB flow-cover models.

4. **Fallback cost when absent**
   - Across all 9 absent-structure control instances (`50v-10`, `cost266-UUE`, `uct-subprob`, `mik-250-20-75-4`, `mas76`, `neos-911970`, `glass4`, `gmu-35-40`, `gen-ip002`), detection took **0.01–5.60 ms** (median **0.22 ms** in pure Python; expected $<0.05\text{ ms}$ in Rust) and separation took **0.00 ms** with **0** cuts emitted.

5. **Family-level transfer on Tier 2 MIPLIB (22-instance scan, up to 4 rounds)**  
   All post-cut LPs passed `lp_after <= solu + tol`; additionally, all Round-1 cuts on `tr12-30` (1,413 cuts), `exp-1-500-5-5` (600 cuts), `beasleyC3` (225 cuts), and `sp150x300d` (85 cuts) were checked directly against HiGHS feasible/optimal MIP solutions with max violation $\le 1.65 \times 10^{-11}$.

   | Instance | MixG | Chains | VUBs | Cuts | LP Before | LP After | MIPLIB SOLU | Gap Closed | Det (ms) | Sep (ms) |
   | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | `tr12-30` | 0 | 12 | 372 | 1822 | 14,210.43 | 130,177.20 | 130,596.00 | **99.64%** | 1.94 | 212.12 |
   | `exp-1-500-5-5` *(unseen)* | 0 | 5 | 250 | 2400 | 28,427.05 | 63,331.69 | 65,887.00 | **93.18%** | 1.63 | 253.50 |
   | `beasleyC3` | 0 | 225 | 1250 | 668 | 40.43 | 362.72 | 754.00 | **45.17%** | 6.23 | 11.29 |
   | `lotsize` | 0 | 5 | 1195 | 2801 | 348,385.35 | 792,050.21 | 1,480,195.00 | **39.20%** | 4.47 | 890.63 |
   | `sp150x300d` *(unseen)* | 0 | 49 | 300 | 154 | 4.89 | 28.77 | 69.00 | **37.25%** | 1.85 | 4.53 |
   | `neos-3627168-kasai` *(unseen)* | 0 | 16 | 462 | 5490 | 945,808.10 | 951,354.91 | 988,585.62 | **12.97%** | 3.37 | 421.02 |
   | `dws008-01` *(unseen)* | 56 | 0 | 4144 | 59 | 584.50 | 2,615.11 | 37,412.60 | **5.51%** | 16.38 | 11.38 |
   | `unitcal_7` *(unseen)* | 0 | 2856 | 14263 | 532 | 19,387,553.38 | 19,400,099.16 | 19,635,558.24 | **5.06%** | 75.33 | 264.69 |
   | `mc11` *(unseen)* | 0 | 4 | 1520 | 819 | 608.84 | 947.64 | 11,689.00 | **3.06%** | 5.56 | 11.12 |
   | `b1c1s1` | 0 | 80 | 2048 | 1920 | 2,866.86 | 3,458.51 | 24,544.25 | **2.73%** | 56.37 | 74.57 |
   | `cmflsp50-24-8-8` | 0 | 50 | 15000 | 0 | 54,633,108.51 | 54,633,108.51 | 55,789,389.89 | 0.00% | 37.43 | 581.86 |
   | `binkar10_1` | 0 | 153 | 357 | 0 | 6,637.19 | 6,637.19 | 6,741.38 | 0.00% | 3.72 | 1.62 |
   | `pg5_34` | 0 | 0 | 2500 | 0 | -16,646.59 | -16,646.59 | -14,339.35 | 0.00% | 2.93 | 1.58 |
   | 9 absent controls *(median)* | 0 | 0 | 0 | 0 | — | — | — | 0.00% | **0.22** | **0.00** |

   *Implementation note for Rust promotion*: Cap cuts added per round via efficacy/orthogonality scoring (e.g., top 100–200 cuts/round instead of all 1,800–5,400 window cuts) and bound chain window width to $W \le 24$ to keep Rust LP re-solve and separation overhead under a few milliseconds.

---

## Study 2: Conflict-Clique Capacity & Disjunctive Packing / Precedence Proofs

### 5-Question Generalization Gate

1. **General mathematical property exploited**
   - **Binary Conflict Graph & Pigeonhole Clique-Cover**: Pairwise literal exclusions $u + v \le 1$ extracted from set-packing/partitioning rows, activated cliques ($\sum x_i \le y$), 2-variable binary truth tables, knapsack pairs ($a_i + a_j > b$), and disjunctive 2-cycles yield maximal clique cuts $\sum_{u \in Q} u \le 1$ and LP-free pigeonhole infeasibility certificates when $N$ disjoint covering rows $\sum_{u \in R_k} u \ge 1$ are covered by $C < N$ cliques.
   - **Big-M Disjunctive Precedence & Scheduling**: 3-variable rows $t_i + p_{ij} \le t_j + M_{ij}(1 - z_{ij})$ with $z_{ij} + z_{ji} = 1$ (or complementary literals) yield:
     - **3-cycle transitivity cuts** $u_{ij} + u_{jk} + u_{ki} \le 2$ whenever $p_{ij} + p_{jk} + p_{ki} > 0$;
     - **1D Disjunctive-Clique Window Capacity Infeasibility Proofs**: $\min_{i \in S} l_i + \sum_{i \in S} p_i > \max_{i \in S}(u_i + p_i) \implies \text{INFEASIBLE}$;
     - **Queyranne (1993) Parallel Scheduling Facets** $\sum_{i \in S} p_i t_i \ge r_S P_S + \frac{1}{2}(P_S^2 - \sum_{i \in S} p_i^2)$ separated in $O(|Q|^2)$ independent of big-$M$.

2. **Independent synthesis & mathematical validity verification**  
   Six synthetic disjunctive packing & scheduling MIPs (verified against exact MIP solutions + 200 feasible schedules; **0 violations**):

   | Synthetic Instance | True Status | LP Before | LP After (Status) | Gap Closed | Cuts | Proofs | Det (ms) | Sep (ms) |
   | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
   | `synth_pigeon_inf_11` (5 items, 4 bins) | INFEASIBLE | 11.82 | 13.01 (OPTIMAL) | — | 3 | `pigeonhole_global(5 > 4)` | 0.17 | 0.09 |
   | `synth_pigeon_inf_12` (7 items, 6 bins) | INFEASIBLE | 10.29 | 10.76 (OPTIMAL) | — | 2 | *(greedy missed 7>6)* | 0.33 | 0.09 |
   | `synth_pigeon_feas_13` (5 items, 5 bins) | OPTIMAL | 40.13 | 46.83 (OPTIMAL) | 5.68% | 2 | — | 0.20 | 0.09 |
   | `synth_sched_inf_21` (7 jobs, tight window) | INFEASIBLE | 180.23 | PROVEN_INFEASIBLE | — | 0 | `disj_window_capacity_infeas(2+81>80)` | 0.19 | 0.00 |
   | `synth_sched_feas_31` (7 jobs) | OPTIMAL | 107.10 | 353.81 (vs 365.81) | **95.38%** | 32 | — | 0.17 | 0.65 |
   | `synth_sched_feas_32` (9 jobs) | OPTIMAL | 154.86 | 652.84 (vs 661.81) | **98.23%** | 87 | — | 0.30 | 1.22 |

3. **Cheap runtime detection**
   - Across 162/240 cached Tier 2 instances ($<1.5\text{ MB}$): **108/162** have binary conflict graphs, **21/162** have 3-variable big-M disjunctive precedence rows, and **6/162** have strict pairwise-disjunctive job cliques (`ic97_potential`, `neos-5107597-kakapo`, `lectsched-5-obj`, `timtab1`, `supportcase26`, `neos-3046615-murg`).
   - Detection of **only** 3-variable disjunctive precedence rows is pure $O(\text{nnz})$ and takes **0.2–4.3 ms** (`0.02–0.09 ms` when absent). By contrast, materializing dense binary conflict graphs costs **144–677 ms** on large set-partitioning instances (`drayage-25-23`, `nursesched-sprint02`, `chromaticindex512-7`).

4. **Fallback cost when absent**
   - On absent controls (`gen-ip002`, `mas76`), full detection took **0.02–0.09 ms** and separation **0.00 ms**.

5. **Family-level transfer on Tier 2 MIPLIB (20-instance scan, up to 3 rounds)**  
   All Round-1 cuts on `neos-3046615-murg` (124 cuts: 102 Queyranne + 22 3-cycle) and `timtab1` (17 Queyranne cuts) were verified directly against HiGHS feasible/optimal MIP solutions with **`max_viol = 0.000e+00`**.

   | Instance | ConfE | BClq | DisjE | Cuts | LP Before | LP After | SOLU | Gap Closed | Det (ms) | Sep (ms) |
   | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | `neos-3046615-murg` | 240 | 240 | 240 | 238 | 192.00 | 1,552.75 | 1,600.00 | **96.64%** | 4.32 | 3.05 |
   | `timtab1` *(unseen)* | 0 | 0 | 50 | 17 | 28,694.00 | 145,001.65 | 764,772.00 | **15.80%** | 0.26 | 0.42 |
   | `neos-5107597-kakapo` *(unseen)* | 2976 | 0 | 6384 | 164 | 0.00 | 0.00 | 3,645.00 | 0.00% | 18.23 | 10.77 |
   | `fhnw-binpack4-4` | 126 | 0 | 156 | 150 | 0.00 | 0.00 | `=inf=` | n/a | 0.67 | 1.92 |
   | `fhnw-binpack4-48` | 840 | 0 | 1190 | 150 | 0.00 | 0.00 | 0.00 | 0.00% | 4.31 | 40.29 |
   | `ic97_potential` *(unseen)* | 0 | 0 | 898 | 60 | 3,868.00 | 3,868.00 | 3,942.00 | 0.00% | 2.13 | 0.96 |
   | `lectsched-5-obj` *(unseen)* | 114 | 0 | 228 | 34 | 0.00 | 0.00 | 24.00 | 0.00% | 12.07 | 0.57 |
   | `neos-4338804-snowy` *(unseen)* | 420 | 0 | 1260 | 23 | 1,447.00 | 1,447.00 | 1,471.00 | 0.00% | 3.15 | 0.47 |
   | `glass4` | 1162 | 36 | 130 | 1 | 800,002,400 | 800,002,400 | 1,200,012,600 | 0.00% | 2.83 | 0.22 |
   | `drayage-25-23`, `csched008`, `nursesched-sprint02`, `assign1-5-8`, `bnatt500` | up to 400k | up to 2162 | 0 | 0 | — | — | — | **0.00%** | 0.98–676.6 | 0.21–3.29 |
   | `gen-ip002`, `mas76` *(controls)* | 0 | 0 | 0 | 0 | — | — | — | 0.00% | **0.02–0.09** | **0.00** |

### Why Study 2 Gets a Split Verdict
- **NO-GO for standalone binary pigeonhole / pairwise conflict-clique capacity prover**: Real MIPLIB packing/assignment/coloring formulations already model maximal cliques explicitly as $\sum x \le 1$ rows (not decomposed pairwise $x_i + x_j \le 1$ edges), so greedy conflict-graph clique separation yielded **0 cuts** and **0/4 infeasibility proofs** on real infeasible Tier 2 instances (`fhnw-binpack4-4`, `bnatt500`, `neos-3988577-wolgan`, `neos859080`; `fhnw-binpack4-4` requires 2D geometric energetic/strip reasoning rather than 1D binary pigeonhole). Building dense pairwise conflict graphs costs up to `677 ms` with zero root bound return.
- **TARGETED GO for Big-M Disjunctive Precedence (Queyranne + 3-Cycle + 1D Window Capacity)**: Recognizing 3-variable big-$M$ precedence rows ($t_i + p_{ij} \le t_j + M(1 - z_{ij})$) avoids conflict-graph bloat entirely (`< 5 ms` when present, `< 0.1 ms` when absent) and bypasses big-$M$ LP weakening completely, closing **96.64%** on `neos-3046615-murg` and **15.80%** on unseen `timtab1` with zero violations.
