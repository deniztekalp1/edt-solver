#!/usr/bin/env python3
"""Discovery Study 2: Conflict-Clique Capacity & Disjunctive Packing/Precedence Proofs.

Implements zero-hardcoding structural recognizers, exact conflict/disjunctive
cut separators & infeasibility provers, an independent synthetic disjunctive
packing & scheduling test suite with mathematical validity verification, and a
multi-instance Tier 2 MIPLIB study.

Mathematical families:
  1. Binary Conflict Graph & Maximal Clique Inequalities (Padberg 1973)
     extracted from set-packing/partitioning rows, activated cliques,
     2-variable binary rows, knapsack pairs, and disjunctive 2-cycles.
  2. Generalized Pigeonhole / Clique-Cover Contradictions (Hall-type
     subset-pigeonhole infeasibility proofs & activated-clique capacity cuts).
  3. Big-M Disjunctive Precedence Proofs & Cuts:
     - 3-cycle transitivity cuts (z_ij + z_jk + z_ki <= 2)
     - 1D Disjunctive-Clique Window Capacity Infeasibility Proofs
     - Queyranne (1993) Parallel Scheduling Facet Inequalities
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mps_utils as mu  # noqa: E402
from mps_utils import Cut  # noqa: E402

EPS = 1e-7
CUT_VIOL_TOL = 1e-5
INF = float("inf")


# Literal encoding: lit = 2*col for (x_col == 1), lit = 2*col + 1 for (x_col == 0)
def pos_lit(col: int) -> int:
    return 2 * col


def neg_lit(col: int) -> int:
    return 2 * col + 1


def comp_lit(lit: int) -> int:
    return lit ^ 1


def lit_col(lit: int) -> int:
    return lit >> 1


def lit_is_neg(lit: int) -> bool:
    return bool(lit & 1)


def lit_val(lit: int, x: Sequence[float]) -> float:
    v = x[lit >> 1]
    return (1.0 - v) if (lit & 1) else v


def lit_sum_leq_cut(lits: Sequence[int], rhs: float, family: str) -> Cut:
    """Convert sum_{u in lits} u <= rhs into original-variable Cut."""
    cmap: Dict[int, float] = {}
    eff_rhs = rhs
    for u in lits:
        c = u >> 1
        if u & 1:
            # 1 - x_c <= ... => -x_c on LHS, rhs -= 1
            cmap[c] = cmap.get(c, 0.0) - 1.0
            eff_rhs -= 1.0
        else:
            cmap[c] = cmap.get(c, 0.0) + 1.0
    terms = sorted((j, v) for j, v in cmap.items() if abs(v) > 1e-12)
    return Cut(terms=terms, sense="L", rhs=eff_rhs, family=family)


# ---------------------------------------------------------------------------
# 1. Conflict Graph, Covering Sets & Disjunctive Precedence Recognizer
# ---------------------------------------------------------------------------


@dataclass
class DisjEdge:
    src: int  # job time-variable column i
    dst: int  # job time-variable column j
    lag: float  # p_ij: when active_lit == 1, t_src + lag <= t_dst
    active_lit: int  # binary literal activating t_src + lag <= t_dst
    big_m: float


@dataclass
class ActivatedClique:
    lits: List[int]  # sum(lits) <= y_col
    y_col: int


@dataclass
class PackingStructures:
    # Pairwise conflict adjacency: lit -> set of conflicting lits
    conflicts: Dict[int, Set[int]] = field(default_factory=lambda: defaultdict(set))
    # Explicit base cliques (each list of lits has sum <= 1)
    base_cliques: List[List[int]] = field(default_factory=list)
    # Activated cliques: sum(lits) <= y_col
    activated_cliques: List[ActivatedClique] = field(default_factory=list)
    # Required covering sets: sum(lits) >= 1 (from = 1 or >= 1 rows)
    cover_sets: List[List[int]] = field(default_factory=list)
    # Disjunctive precedence edges (t_i + p_ij <= t_j when active_lit == 1)
    disj_edges: List[DisjEdge] = field(default_factory=list)
    # Pairwise-disjunctive job adjacency: time_col -> dict[neighbor_col -> (p_ij, p_ji)]
    disj_job_adj: Dict[int, Dict[int, Tuple[float, float]]] = field(default_factory=lambda: defaultdict(dict))
    # Immediate contradiction proofs found during detection
    infeas_proofs: List[str] = field(default_factory=list)
    # Counts for telemetry
    n_packing_rows: int = 0
    n_knapsack_edges: int = 0
    n_two_var_edges: int = 0
    n_disj_2cycle_edges: int = 0
    detect_ms: float = 0.0


def _add_conflict(conflicts: Dict[int, Set[int]], u: int, v: int, max_deg: int = 2000) -> bool:
    if u == v or u == comp_lit(v):
        return False
    if v in conflicts[u]:
        return False
    if len(conflicts[u]) >= max_deg or len(conflicts[v]) >= max_deg:
        return False
    conflicts[u].add(v)
    conflicts[v].add(u)
    return True


def detect_packing_structures(
    model: mu.MpsModel,
    *,
    max_clique_row_len: int = 120,
    max_knapsack_row_len: int = 100,
    max_total_edges: int = 400_000,
) -> PackingStructures:
    t_start = time.perf_counter()
    st = PackingStructures()
    edge_count = 0

    # Precompute binary column flags for fast inner loops
    is_bin = [model.is_binary(j) for j in range(model.num_cols)]

    # Keep track of literal-pair cover sets (u + v >= 1) to recognize strict disjunctions
    disj_cover_pairs: Set[Tuple[int, int]] = set()

    for i, row in enumerate(model.rows):
        rlen = len(row)
        if rlen < 2:
            continue

        lo = model.row_lhs[i]
        hi = model.row_rhs[i]

        # Check pure-binary rows
        all_bin = all(is_bin[j] for j, _ in row)
        if all_bin:
            # --- Case 1: 2-variable pure-binary row: exact 4-case truth table ---
            if rlen == 2:
                (c0, a0), (c1, a1) = row
                allowed: List[Tuple[int, int]] = []
                for v0 in (0, 1):
                    for v1 in (0, 1):
                        val = a0 * v0 + a1 * v1
                        if val >= lo - 1e-7 and val <= hi + 1e-7:
                            allowed.append((v0, v1))
                if not allowed:
                    st.infeas_proofs.append(f"2var_binary_unsat(row={i})")
                else:
                    allowed_set = set(allowed)
                    for v0 in (0, 1):
                        for v1 in (0, 1):
                            if (v0, v1) not in allowed_set:
                                u = pos_lit(c0) if v0 == 1 else neg_lit(c0)
                                v = pos_lit(c1) if v1 == 1 else neg_lit(c1)
                                if edge_count < max_total_edges and _add_conflict(st.conflicts, u, v):
                                    st.n_two_var_edges += 1
                                    edge_count += 1
                                # Note: forbidding (0, 0) means u=pos(c0) or v=pos(c1) must hold: u + v >= 1!
                                cu, cv = comp_lit(u), comp_lit(v)
                                disj_cover_pairs.add((min(cu, cv), max(cu, cv)))
                # Also record as cover set / clique if applicable
                if (0, 0) not in allowed and len(allowed) >= 1:
                    st.cover_sets.append([pos_lit(c0), pos_lit(c1)])
                if (1, 1) not in allowed and len(allowed) >= 1:
                    st.base_cliques.append([pos_lit(c0), pos_lit(c1)])
                    st.n_packing_rows += 1
                continue

            # --- Case 2: Unit-magnitude (+/-1) rows: packing, partitioning, covering, activated cliques ---
            unit_ok = all(abs(abs(a) - 1.0) <= 1e-9 for _, a in row)
            if unit_ok:
                # Check <= hi form: sum_{pos} x_j + sum_{neg} (1 - x_j) <= hi + n_neg
                pos_lits = [pos_lit(j) for j, a in row if a > 0]
                neg_lits = [neg_lit(j) for j, a in row if a < 0]
                n_neg = len(neg_lits)
                n_pos = len(pos_lits)

                if math.isfinite(hi):
                    eff_rhs = hi + n_neg
                    if abs(eff_rhs - 1.0) <= 1e-7:
                        # Exact clique: sum(pos_lits + neg_lits) <= 1
                        clq = pos_lits + neg_lits
                        st.base_cliques.append(clq)
                        st.n_packing_rows += 1
                        # Check activated clique pattern: sum(pos_lits) - y <= 0 (i.e., n_neg == 1, hi == 0)
                        if n_neg == 1 and abs(hi) <= 1e-7 and n_pos >= 2:
                            st.activated_cliques.append(ActivatedClique(lits=list(pos_lits), y_col=lit_col(neg_lits[0])))
                        if len(clq) <= max_clique_row_len and edge_count < max_total_edges:
                            for a_idx in range(len(clq)):
                                ua = clq[a_idx]
                                for b_idx in range(a_idx + 1, len(clq)):
                                    if _add_conflict(st.conflicts, ua, clq[b_idx]):
                                        edge_count += 1
                                    if edge_count >= max_total_edges:
                                        break
                                if edge_count >= max_total_edges:
                                    break

                if math.isfinite(lo):
                    # >= lo form: sum_{pos} x_j + sum_{neg} (1 - x_j) >= lo + n_neg
                    eff_lo = lo + n_neg
                    if eff_lo >= 1.0 - 1e-7 and abs(eff_lo - 1.0) <= 1e-7:
                        st.cover_sets.append(pos_lits + neg_lits)
                    # Also check negated <= -lo form: sum_{neg} x_j + sum_{pos} (1 - x_j) <= -lo + n_pos
                    eff_rhs_g = -lo + n_pos
                    if abs(eff_rhs_g - 1.0) <= 1e-7:
                        clq_g = [pos_lit(lit_col(u)) for u in neg_lits] + [neg_lit(lit_col(u)) for u in pos_lits]
                        st.base_cliques.append(clq_g)
                        st.n_packing_rows += 1
                        if n_pos == 1 and abs(lo) <= 1e-7 and n_neg >= 2:
                            st.activated_cliques.append(
                                ActivatedClique(
                                    lits=[pos_lit(lit_col(u)) for u in neg_lits],
                                    y_col=lit_col(pos_lits[0]),
                                )
                            )
                        if len(clq_g) <= max_clique_row_len and edge_count < max_total_edges:
                            for a_idx in range(len(clq_g)):
                                ua = clq_g[a_idx]
                                for b_idx in range(a_idx + 1, len(clq_g)):
                                    if _add_conflict(st.conflicts, ua, clq_g[b_idx]):
                                        edge_count += 1
                                    if edge_count >= max_total_edges:
                                        break
                                if edge_count >= max_total_edges:
                                    break
                continue

            # --- Case 3: Pure-binary knapsack pairwise conflicts ---
            if rlen <= max_knapsack_row_len and edge_count < max_total_edges:
                for sgn, rhs_v in ((1.0, hi), (-1.0, -lo)):
                    if not math.isfinite(rhs_v):
                        continue
                    # Transform to positive coefficients using complements
                    eff_rhs = rhs_v
                    items: List[Tuple[float, int]] = []
                    for j, a in row:
                        ca = sgn * a
                        if ca > 1e-12:
                            items.append((ca, pos_lit(j)))
                        elif ca < -1e-12:
                            items.append((-ca, neg_lit(j)))
                            eff_rhs += -ca
                    items.sort(key=lambda t: -t[0])
                    if len(items) >= 2 and items[0][0] + items[1][0] > eff_rhs + 1e-7:
                        for a_idx in range(len(items)):
                            wa, ua = items[a_idx]
                            if a_idx + 1 < len(items) and wa + items[a_idx + 1][0] <= eff_rhs + 1e-7:
                                break
                            for b_idx in range(a_idx + 1, len(items)):
                                wb, ub = items[b_idx]
                                if wa + wb > eff_rhs + 1e-7:
                                    if _add_conflict(st.conflicts, ua, ub):
                                        st.n_knapsack_edges += 1
                                        edge_count += 1
                                        if edge_count >= max_total_edges:
                                            break
                                else:
                                    break
                            if edge_count >= max_total_edges:
                                break
            continue

        # --- Case 4: Big-M Disjunctive Precedence Row (2 non-binary time vars + 1 binary) ---
        if rlen == 3:
            bins = [(j, a) for j, a in row if is_bin[j]]
            others = [(j, a) for j, a in row if not is_bin[j]]
            if len(bins) == 1 and len(others) == 2:
                (zb, az) = bins[0]
                (t0, a0), (t1, a1) = others
                # Need opposite equal-magnitude coeffs on t0 and t1
                if abs(a0 + a1) <= 1e-8 * max(1.0, abs(a0), abs(a1)) and abs(a0) > 1e-12:
                    mag = abs(a0)
                    # Convert each finite bound to: t_src - t_dst + c_z * z <= rhs_norm
                    # i.e. t_src + (-rhs_norm) <= t_dst + (-c_z) * z
                    variants: List[Tuple[float, float]] = []
                    if math.isfinite(hi):
                        variants.append((1.0, hi))
                    if math.isfinite(lo):
                        variants.append((-1.0, -lo))
                    for sgn, bval in variants:
                        c0 = (sgn * a0) / mag  # +1 or -1
                        cz = (sgn * az) / mag
                        rhs_n = bval / mag
                        if c0 > 0:
                            src, dst = t0, t1
                        else:
                            src, dst = t1, t0
                        # Inequality is: t_src - t_dst + cz * z <= rhs_n
                        # At z = 0: t_src + (-rhs_n) <= t_dst
                        # At z = 1: t_src + (cz - rhs_n) <= t_dst
                        lag_z0 = -rhs_n
                        lag_z1 = cz - rhs_n
                        # Identify which value of z activates a positive lag (and the other is big-M relaxed)
                        if lag_z0 > 1e-7 and lag_z1 < -1e-7:
                            # Active when z == 0 (neg_lit(zb)), big_M = lag_z0 - lag_z1 = -cz > 0
                            st.disj_edges.append(
                                DisjEdge(src=src, dst=dst, lag=lag_z0, active_lit=neg_lit(zb), big_m=-cz)
                            )
                        elif lag_z1 > 1e-7 and lag_z0 < -1e-7:
                            # Active when z == 1 (pos_lit(zb)), big_M = lag_z1 - lag_z0 = cz > 0
                            st.disj_edges.append(
                                DisjEdge(src=src, dst=dst, lag=lag_z1, active_lit=pos_lit(zb), big_m=cz)
                            )

    # Process disjunctive precedence edges:
    # 1) 1-var time-window contradiction (lb[src] + lag > ub[dst] => active_lit = 0)
    # 2) 2-cycle conflicts (t_i + p_ij <= t_j and t_j + p_ji <= t_i with p_ij + p_ji > 0 => u_ij + u_ji <= 1)
    # 3) Pairwise-disjunctive job graph (when u_ij + u_ji >= 1, i.e., one MUST precede the other!)
    edge_by_pair: Dict[Tuple[int, int], List[DisjEdge]] = defaultdict(list)
    for e in st.disj_edges:
        edge_by_pair[(e.src, e.dst)].append(e)

    seen_job_pairs: Set[Tuple[int, int]] = set()
    for (u_job, v_job), fwd_list in edge_by_pair.items():
        if u_job >= v_job:
            continue
        rev_list = edge_by_pair.get((v_job, u_job))
        if not rev_list:
            continue
        for ef in fwd_list:
            for er in rev_list:
                if ef.lag + er.lag > 1e-7:
                    if _add_conflict(st.conflicts, ef.active_lit, er.active_lit):
                        st.n_disj_2cycle_edges += 1
                    # Check if ef.active_lit + er.active_lit >= 1 (strict disjunction!)
                    is_strict = (
                        ef.active_lit == comp_lit(er.active_lit)
                        or (min(ef.active_lit, er.active_lit), max(ef.active_lit, er.active_lit)) in disj_cover_pairs
                    )
                    if is_strict and (u_job, v_job) not in seen_job_pairs:
                        seen_job_pairs.add((u_job, v_job))
                        st.disj_job_adj[u_job][v_job] = (ef.lag, er.lag)
                        st.disj_job_adj[v_job][u_job] = (er.lag, ef.lag)

    st.detect_ms = (time.perf_counter() - t_start) * 1000.0
    return st


# ---------------------------------------------------------------------------
# 2. Exact Pigeonhole / Clique-Cover & Disjunctive Capacity Provers
# ---------------------------------------------------------------------------


def check_pigeonhole_and_capacity(
    model: mu.MpsModel,
    st: PackingStructures,
) -> Tuple[List[str], List[Cut]]:
    """Run LP-free pigeonhole/clique-cover contradiction checks and global capacity cuts."""
    proofs: List[str] = list(st.infeas_proofs)
    global_cuts: List[Cut] = []

    # --- A. Generalized Pigeonhole / Hall Subset-Clique-Cover Contradiction ---
    # Check whether a set of pairwise-disjoint covering rows R_1..R_N (sum_{u in R_k} u >= 1)
    # is covered by C < N cliques from base_cliques (or conflict graph).
    if st.cover_sets and st.base_cliques and len(st.cover_sets) <= 4000 and len(st.base_cliques) <= 8000:
        # Index: literal -> list of base clique IDs containing it
        lit_to_clq: Dict[int, List[int]] = defaultdict(list)
        for cid, clq in enumerate(st.base_cliques):
            for u in clq:
                lit_to_clq[u].append(cid)

        # Deduplicate and sort cover sets by ascending size (smallest first!)
        uniq_covers: List[List[int]] = []
        seen_cov: Set[Tuple[int, ...]] = set()
        for r in st.cover_sets:
            key = tuple(sorted(set(r)))
            if key and key not in seen_cov:
                seen_cov.add(key)
                uniq_covers.append(list(key))
        uniq_covers.sort(key=len)

        # 1) Global greedy disjoint packing of cover sets -> greedy set-cover by base cliques
        used_lits: Set[int] = set()
        disj_covers: List[List[int]] = []
        for r in uniq_covers:
            if not any(u in used_lits for u in r):
                disj_covers.append(r)
                used_lits.update(r)

        if 2 <= len(disj_covers) <= 1000:
            # Build candidate cliques by lifting base cliques with conflict-graph neighbors
            # (so pairwise edges x_i + x_j <= 1 merge into their true maximal cliques!)
            uncovered = set(used_lits)
            chosen_cliques = 0
            # First greedily cover using conflict-graph maximal cliques restricted to uncovered
            # (and large base cliques with >= 3 elements in uncovered)
            large_base = [
                set(clq) & uncovered for clq in st.base_cliques if len(clq) >= 3
            ]
            large_base = [s for s in large_base if len(s) >= 3]
            while uncovered and chosen_cliques <= len(disj_covers) + 5:
                # Option 1: best large base clique
                best_set: Set[int] = set()
                if large_base:
                    cand = max(large_base, key=len)
                    if len(cand) >= 3:
                        best_set = set(cand)
                # Option 2: grow maximal conflict clique in uncovered from highest-degree literal in uncovered
                best_u = max(uncovered, key=lambda u: len(st.conflicts.get(u, set()) & uncovered))
                grow = {best_u}
                nbrs_in = sorted(
                    st.conflicts.get(best_u, set()) & uncovered,
                    key=lambda v: -len(st.conflicts.get(v, set()) & uncovered),
                )
                for v in nbrs_in:
                    if all(v in st.conflicts[w] for w in grow):
                        grow.add(v)
                if len(grow) >= len(best_set):
                    best_set = grow
                if not best_set:
                    best_set = {best_u}
                uncovered -= best_set
                chosen_cliques += 1
                if large_base:
                    large_base = [s - best_set for s in large_base if len(s - best_set) >= 3]

            if not uncovered and len(disj_covers) > chosen_cliques:
                proofs.append(
                    f"pigeonhole_global(disjoint_covers={len(disj_covers)} > clique_cover={chosen_cliques})"
                )

        # 2) Hall Subset-Pigeonhole: grow subsets of base cliques that completely contain > |S| disjoint covers!
        if not proofs and len(uniq_covers) <= 1500 and len(st.base_cliques) <= 4000:
            clq_cover_hits: Dict[int, List[int]] = defaultdict(list)
            for rid, r in enumerate(uniq_covers):
                cids_r: Set[int] = set()
                for u in r:
                    cids_r.update(lit_to_clq.get(u, ()))
                for cid in cids_r:
                    clq_cover_hits[cid].append(rid)

            seed_cids = sorted(clq_cover_hits.keys(), key=lambda c: -len(clq_cover_hits[c]))[:30]
            for seed in seed_cids:
                union_lits = set(st.base_cliques[seed])
                used_cids = {seed}
                for _step in range(12):
                    contained = [r for r in uniq_covers if all(u in union_lits for u in r)]
                    seen_u: Set[int] = set()
                    n_disj = 0
                    for r in contained:
                        if not any(u in seen_u for u in r):
                            seen_u.update(r)
                            n_disj += 1
                    if n_disj > len(used_cids):
                        proofs.append(
                            f"pigeonhole_hall_subset(disjoint_covers={n_disj} > cliques={len(used_cids)})"
                        )
                        break
                    best_next: Optional[int] = None
                    best_score = 0
                    for rid in clq_cover_hits.get(seed, ()):
                        r = uniq_covers[rid]
                        missing = [u for u in r if u not in union_lits]
                        if 1 <= len(missing) <= 4:
                            common = set(lit_to_clq.get(missing[0], ()))
                            for u in missing[1:]:
                                common &= set(lit_to_clq.get(u, ()))
                            for cid in common:
                                if cid in used_cids:
                                    continue
                                sc = sum(1 for u in st.base_cliques[cid] if u not in union_lits)
                                if sc > best_score:
                                    best_score = sc
                                    best_next = cid
                    if best_next is None:
                        break
                    used_cids.add(best_next)
                    union_lits.update(st.base_cliques[best_next])
                if proofs:
                    break

    # --- B. Activated-Clique Pigeonhole Capacity Cut: sum_{c in K'} y_c >= N_disj ---
    # Fast incremental check: group activated cliques by their activation binary y_col;
    # if a disjoint set of cover rows is covered by activated cliques, derive sum(y_c) >= N_disj.
    if st.activated_cliques and st.cover_sets and len(st.activated_cliques) <= 30000:
        # Check for single-clique / star covering: if a single cover row R is covered by distinct y_cols
        # OR check disjoint covers covered by the activated clique union (bounded to <= 2000 covers).
        if len(st.cover_sets) <= 4000:
            act_union: Set[int] = set()
            act_by_lit: Dict[int, List[int]] = defaultdict(list)
            for aid, ac in enumerate(st.activated_cliques):
                for u in ac.lits:
                    act_union.add(u)
                    act_by_lit[u].append(aid)

            contained_covs = [r for r in st.cover_sets if all(u in act_union for u in r)]
            contained_covs.sort(key=len)
            seen_l: Set[int] = set()
            disj_c: List[List[int]] = []
            for r in contained_covs:
                if not any(u in seen_l for u in r):
                    disj_c.append(r)
                    seen_l.update(r)
            if 2 <= len(disj_c) <= 1000:
                uncov = set(seen_l)
                used_aids: List[int] = []
                acounts: Dict[int, int] = defaultdict(int)
                for u in uncov:
                    for aid in act_by_lit.get(u, ()):
                        acounts[aid] += 1
                while uncov and acounts and len(used_aids) <= len(disj_c) + 10:
                    best_aid = max(acounts, key=acounts.__getitem__)
                    if acounts[best_aid] <= 0:
                        break
                    used_aids.append(best_aid)
                    hit = [u for u in st.activated_cliques[best_aid].lits if u in uncov]
                    for u in hit:
                        uncov.remove(u)
                        for aid in act_by_lit.get(u, ()):
                            if aid in acounts:
                                acounts[aid] -= 1
                    del acounts[best_aid]
                if not uncov and used_aids:
                    ymap: Dict[int, float] = {}
                    for aid in used_aids:
                        yc = st.activated_cliques[aid].y_col
                        ymap[yc] = ymap.get(yc, 0.0) + 1.0
                    max_lhs = sum(c * model.ub[yc] for yc, c in ymap.items())
                    if max_lhs < len(disj_c) - 1e-7:
                        proofs.append(
                            f"activated_pigeonhole_infeas(need={len(disj_c)} > max_cap={max_lhs:.1f})"
                        )
                    else:
                        terms = sorted(ymap.items())
                        global_cuts.append(Cut(terms=terms, sense="G", rhs=float(len(disj_c)), family="pigeonhole_cap"))

    # --- C. 1D Disjunctive-Clique Window Capacity Infeasibility Proof ---
    if st.disj_job_adj:
        job_cliques = _find_job_cliques(st.disj_job_adj)
        for Q in job_cliques:
            if len(Q) < 2:
                continue
            # Minimum outgoing lag p_i = min_{j in Q\{i}} p_{ij}
            p_map: Dict[int, float] = {}
            for i_j in Q:
                p_map[i_j] = min(st.disj_job_adj[i_j][k][0] for k in Q if k != i_j)
            if any(p <= 1e-9 for p in p_map.values()):
                continue
            # Check all time-window subsets S(r, d) = {i in Q : lb[i] >= r and ub[i] + p_i <= d}
            # If r + sum_{i in S} p_i > d -> INFEASIBLE!
            r_vals = sorted({model.lb[i_j] for i_j in Q if math.isfinite(model.lb[i_j])})
            d_vals = sorted({model.ub[i_j] + p_map[i_j] for i_j in Q if math.isfinite(model.ub[i_j])})
            for r in r_vals:
                for d in d_vals:
                    if d < r:
                        continue
                    sub = [i_j for i_j in Q if model.lb[i_j] >= r - 1e-9 and model.ub[i_j] + p_map[i_j] <= d + 1e-9]
                    if len(sub) >= 2:
                        total_p = sum(p_map[i_j] for i_j in sub)
                        if r + total_p > d + 1e-6:
                            proofs.append(
                                f"disj_window_capacity_infeas(|S|={len(sub)}, r={r:g}+sum_p={total_p:g} > d={d:g})"
                            )
                            break
                if proofs:
                    break

    return proofs, global_cuts


def _find_job_cliques(disj_job_adj: Dict[int, Dict[int, Tuple[float, float]]], max_cliques: int = 32) -> List[List[int]]:
    """Greedily find maximal cliques in the pairwise-disjunctive job graph."""
    nodes = sorted(disj_job_adj.keys(), key=lambda u: -len(disj_job_adj[u]))
    cliques: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()
    for seed in nodes:
        if len(cliques) >= max_cliques:
            break
        q = [seed]
        cands = sorted(disj_job_adj[seed].keys(), key=lambda u: -len(disj_job_adj[u]))
        for v in cands:
            if all(v in disj_job_adj[w] for w in q):
                q.append(v)
        key = tuple(sorted(q))
        if len(key) >= 2 and key not in seen:
            seen.add(key)
            cliques.append(list(key))
    return cliques


# ---------------------------------------------------------------------------
# 3. LP-Driven Cut Separators (Conflict Cliques, 3-Cycles, Queyranne)
# ---------------------------------------------------------------------------


def separate_conflict_cliques(
    st: PackingStructures,
    x_lp: Sequence[float],
    max_cuts: int = 150,
) -> List[Cut]:
    """Separate violated conflict-clique inequalities sum_{u in Q} u <= 1 via greedy weighted cliques."""
    if not st.conflicts:
        return []
    # Collect active literals with positive LP value and conflict neighbors
    active = [
        (lit_val(u, x_lp), u)
        for u, nbrs in st.conflicts.items()
        if nbrs and lit_val(u, x_lp) > 0.05
    ]
    if not active:
        return []
    active.sort(key=lambda t: -t[0])

    # Pre-hash base cliques to skip cuts already identical to a single base row
    base_set: Set[Tuple[int, ...]] = {tuple(sorted(c)) for c in st.base_cliques if len(c) <= 60}

    found: List[Tuple[float, Cut]] = []
    seen_q: Set[Tuple[int, ...]] = set()
    # Check top 300 highest-LP literals as clique seeds
    for val_u, u in active[:300]:
        nbrs_u = st.conflicts[u]
        # Candidate neighbors with positive LP value sorted descending
        cands = sorted(
            ((lit_val(v, x_lp), v) for v in nbrs_u if lit_val(v, x_lp) > 0.02),
            key=lambda t: -t[0],
        )
        if not cands:
            continue
        # Quick upper bound: if u + sum(cands) <= 1, skip immediately
        if val_u + sum(v for v, _ in cands) <= 1.0 + CUT_VIOL_TOL:
            continue

        # Greedy weighted maximal clique
        q = [u]
        q_sum = val_u
        for val_v, v in cands:
            nbrs_v = st.conflicts[v]
            if all(w in nbrs_v for w in q):
                q.append(v)
                q_sum += val_v
        if q_sum > 1.0 + CUT_VIOL_TOL and len(q) >= 3:
            key = tuple(sorted(q))
            if key not in seen_q and key not in base_set:
                seen_q.add(key)
                cut = lit_sum_leq_cut(q, 1.0, "conflict_clique")
                viol = cut.violation(x_lp)
                if viol > CUT_VIOL_TOL:
                    found.append((viol, cut))

    found.sort(key=lambda t: -t[0])
    return [c for _, c in found[:max_cuts]]


def separate_disjunctive_3cycles(
    st: PackingStructures,
    x_lp: Sequence[float],
    max_cuts: int = 150,
) -> List[Cut]:
    """Separate 3-cycle transitivity cuts u_ij + u_jk + u_ki <= 2 on disjunctive precedence edges."""
    if not st.disj_edges:
        return []
    # Index directed edges: src -> list of (dst, lag, active_lit, lp_val)
    out_adj: Dict[int, List[Tuple[int, float, int, float]]] = defaultdict(list)
    pair_map: Dict[Tuple[int, int], Tuple[float, int, float]] = {}
    for e in st.disj_edges:
        lv = lit_val(e.active_lit, x_lp)
        if lv <= 0.05:
            continue
        prev = pair_map.get((e.src, e.dst))
        if prev is None or lv > prev[2]:
            pair_map[(e.src, e.dst)] = (e.lag, e.active_lit, lv)
    for (s, d), (lag, alit, lv) in pair_map.items():
        out_adj[s].append((d, lag, alit, lv))

    found: List[Tuple[float, Cut]] = []
    seen: Set[Tuple[int, int, int]] = set()
    for i in sorted(out_adj.keys()):
        for j, lag_ij, lit_ij, v_ij in out_adj[i]:
            if j <= i:
                continue
            for k, lag_jk, lit_jk, v_jk in out_adj.get(j, ()):
                if k <= i:
                    continue
                back = pair_map.get((k, i))
                if back is None:
                    continue
                lag_ki, lit_ki, v_ki = back
                if lag_ij + lag_jk + lag_ki <= 1e-7:
                    continue
                if v_ij + v_jk + v_ki > 2.0 + CUT_VIOL_TOL:
                    key = tuple(sorted((lit_ij, lit_jk, lit_ki)))
                    if key in seen or len(set(key)) < 3:
                        continue
                    seen.add(key)
                    cut = lit_sum_leq_cut([lit_ij, lit_jk, lit_ki], 2.0, "disj_3cycle")
                    viol = cut.violation(x_lp)
                    if viol > CUT_VIOL_TOL:
                        found.append((viol, cut))
    found.sort(key=lambda t: -t[0])
    return [c for _, c in found[:max_cuts]]


def separate_queyranne_cuts(
    model: mu.MpsModel,
    st: PackingStructures,
    x_lp: Sequence[float],
    max_cuts: int = 120,
) -> List[Cut]:
    """Exact separation of Queyranne (1993) parallel scheduling inequalities on disjunctive job cliques."""
    if not st.disj_job_adj:
        return []
    job_cliques = _find_job_cliques(st.disj_job_adj)
    found: List[Tuple[float, Cut]] = []
    seen_s: Set[Tuple[int, ...]] = set()

    for Q in job_cliques:
        if len(Q) < 2:
            continue
        p_map = {i_j: min(st.disj_job_adj[i_j][k][0] for k in Q if k != i_j) for i_j in Q}
        if any(p <= 1e-9 for p in p_map.values()):
            continue
        # Only use jobs with finite lower bound lb[t_i]
        finite_q = [i_j for i_j in Q if math.isfinite(model.lb[i_j])]
        if len(finite_q) < 2:
            continue
        r_vals = sorted({model.lb[i_j] for i_j in finite_q})

        for r in r_vals:
            sub = [i_j for i_j in finite_q if model.lb[i_j] >= r - 1e-9]
            if len(sub) < 2:
                continue
            # Sort ascending by LP start time t*_i (exact for supermodular Queyranne function!)
            sub.sort(key=lambda i_j: x_lp[i_j])
            p_sum = 0.0
            p_sq_sum = 0.0
            lhs_val = 0.0
            prefix: List[int] = []
            for i_j in sub:
                p_i = p_map[i_j]
                prefix.append(i_j)
                p_sum += p_i
                p_sq_sum += p_i * p_i
                lhs_val += p_i * x_lp[i_j]
                if len(prefix) >= 2:
                    rhs = r * p_sum + 0.5 * (p_sum * p_sum - p_sq_sum)
                    viol = rhs - lhs_val
                    if viol > CUT_VIOL_TOL * max(1.0, abs(rhs) * 1e-4):
                        key = tuple(sorted(prefix))
                        if key not in seen_s:
                            seen_s.add(key)
                            terms = sorted((k, p_map[k]) for k in prefix)
                            cut = Cut(terms=terms, sense="G", rhs=rhs, family="queyranne")
                            rv = cut.violation(x_lp)
                            if rv > CUT_VIOL_TOL:
                                found.append((rv / max(1.0, abs(rhs)), cut))

    found.sort(key=lambda t: -t[0])
    return [c for _, c in found[:max_cuts]]


def deduplicate_cuts(cuts: Sequence[Cut]) -> List[Cut]:
    seen: Set[Tuple[Tuple[int, int], ...]] = set()
    out: List[Cut] = []
    for c in cuts:
        terms, rhs = c.normalized_leq()
        if not terms:
            continue
        norm = math.sqrt(sum(v * v for _, v in terms) + rhs * rhs)
        if norm <= 1e-12:
            continue
        sig = tuple((j, round((v / norm) * 1e5)) for j, v in terms) + ((-1, round((rhs / norm) * 1e5)),)
        if sig not in seen:
            seen.add(sig)
            out.append(c)
    return out


def separate_all(
    model: mu.MpsModel,
    st: PackingStructures,
    x_lp: Sequence[float],
    global_cuts: Sequence[Cut],
) -> Tuple[List[Cut], float]:
    t0 = time.perf_counter()
    cuts: List[Cut] = []
    for gc in global_cuts:
        if gc.violation(x_lp) > CUT_VIOL_TOL:
            cuts.append(gc)
    cuts.extend(separate_conflict_cliques(st, x_lp))
    cuts.extend(separate_disjunctive_3cycles(st, x_lp))
    cuts.extend(separate_queyranne_cuts(model, st, x_lp))
    cuts = deduplicate_cuts(cuts)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return cuts, dt_ms


# ---------------------------------------------------------------------------
# 4. Independent Synthetic Disjunctive Packing & Scheduling Generator
# ---------------------------------------------------------------------------


def build_synth_pigeonhole_mip(seed: int, n_items: int, n_bins: int, infeasible: bool) -> mu.MpsModel:
    """Synthetic binary assignment/coloring MIP where N items compete for C exclusive bins/slots."""
    rng = random.Random(seed)
    # Variables: x_{i,b} for i in 0..n_items-1, b in 0..n_bins-1, plus optional bin activation y_b
    col_names: List[str] = []
    obj: List[float] = []
    for i in range(n_items):
        for b in range(n_bins):
            col_names.append(f"x_{i}_{b}")
            obj.append(round(rng.uniform(1.0, 5.0), 2))
    if not infeasible:
        for b in range(n_bins):
            col_names.append(f"y_{b}")
            obj.append(round(rng.uniform(20.0, 35.0), 2))
    n_cols = len(col_names)
    col_index = {c: idx for idx, c in enumerate(col_names)}

    row_names: List[str] = []
    row_sense: List[str] = []
    row_lhs: List[float] = []
    row_rhs: List[float] = []
    rows: List[List[Tuple[int, float]]] = []

    # Every item must be assigned to 1 bin: sum_b x_{i,b} = 1
    for i in range(n_items):
        row_names.append(f"ITEM_{i}")
        row_sense.append("E")
        row_lhs.append(1.0)
        row_rhs.append(1.0)
        rows.append([(col_index[f"x_{i}_{b}"], 1.0) for b in range(n_bins)])

    # Pairwise conflict formulation (instead of explicit sum_i x_{i,b} <= 1!):
    # Every pair (i, j) in the same bin has x_{i,b} + x_{j,b} <= 1 (or <= y_b)!
    # Notice: the LP relaxation with pairwise edges allows x_{i,b} = 1/n_bins (fractional = 0.5 or less!),
    # hiding the infeasibility completely from the LP relaxation when n_items = n_bins + 1!
    for b in range(n_bins):
        if infeasible:
            for i in range(n_items):
                for j in range(i + 1, n_items):
                    row_names.append(f"CONF_{b}_{i}_{j}")
                    row_sense.append("L")
                    row_lhs.append(-INF)
                    row_rhs.append(1.0)
                    rows.append([(col_index[f"x_{i}_{b}"], 1.0), (col_index[f"x_{j}_{b}"], 1.0)])
        else:
            # Activated clique + pairwise conflicts
            for i in range(n_items):
                for j in range(i + 1, n_items):
                    row_names.append(f"CONF_{b}_{i}_{j}")
                    row_sense.append("L")
                    row_lhs.append(-INF)
                    row_rhs.append(1.0)
                    rows.append([(col_index[f"x_{i}_{b}"], 1.0), (col_index[f"x_{j}_{b}"], 1.0)])
            for i in range(n_items):
                row_names.append(f"ACT_{b}_{i}")
                row_sense.append("L")
                row_lhs.append(-INF)
                row_rhs.append(0.0)
                rows.append(sorted([(col_index[f"x_{i}_{b}"], 1.0), (col_index[f"y_{b}"], -1.0)]))

    row_index = {r: idx for idx, r in enumerate(row_names)}
    model = mu.MpsModel(
        name=f"synth_pigeon_{'inf' if infeasible else 'feas'}_{seed}",
        obj_name="OBJ",
        obj_sense=1,
        col_names=col_names,
        col_index=col_index,
        obj=obj,
        lb=[0.0] * n_cols,
        ub=[1.0] * n_cols,
        is_int=[True] * n_cols,
        row_names=row_names,
        row_index=row_index,
        row_sense=row_sense,
        row_lhs=row_lhs,
        row_rhs=row_rhs,
        rows=rows,
    )
    model.build_col_index()
    return model


def build_synth_disj_sched_mip(
    seed: int,
    n_jobs: int = 8,
    infeasible_window: bool = False,
) -> Tuple[mu.MpsModel, List[List[float]]]:
    """Synthetic single-machine big-M disjunctive scheduling MIP (+ exact feasible schedules)."""
    rng = random.Random(seed)
    p = [float(rng.randint(5, 18)) for _ in range(n_jobs)]
    r = [float(rng.randint(0, 12)) for _ in range(n_jobs)]
    w = [round(rng.uniform(1.0, 5.0), 2) for _ in range(n_jobs)]
    total_p = sum(p)
    horizon = (min(r) + total_p - 3.0) if infeasible_window else (max(r) + total_p + 20.0)
    big_m = max(1000.0, horizon * 5.0)

    # Columns: t_0..t_{n-1}, z_{i,j} for i != j
    col_names: List[str] = [f"t{i}" for i in range(n_jobs)]
    obj: List[float] = list(w)
    lb: List[float] = list(r)
    ub: List[float] = [max(r[i], horizon - p[i]) for i in range(n_jobs)]
    is_int: List[bool] = [False] * n_jobs

    for i in range(n_jobs):
        for j in range(n_jobs):
            if i == j:
                continue
            col_names.append(f"z_{i}_{j}")
            obj.append(0.0)
            lb.append(0.0)
            ub.append(1.0)
            is_int.append(True)

    col_index = {c: idx for idx, c in enumerate(col_names)}
    row_names: List[str] = []
    row_sense: List[str] = []
    row_lhs: List[float] = []
    row_rhs: List[float] = []
    rows: List[List[Tuple[int, float]]] = []

    # Pairwise disjunction: z_ij + z_ji = 1
    for i in range(n_jobs):
        for j in range(i + 1, n_jobs):
            row_names.append(f"ORD_{i}_{j}")
            row_sense.append("E")
            row_lhs.append(1.0)
            row_rhs.append(1.0)
            rows.append(sorted([(col_index[f"z_{i}_{j}"], 1.0), (col_index[f"z_{j}_{i}"], 1.0)]))

    # Big-M precedence: t_j - t_i + M * (1 - z_ij) >= p_i  <=>  t_j - t_i - M*z_ij >= p_i - M
    for i in range(n_jobs):
        for j in range(n_jobs):
            if i == j:
                continue
            row_names.append(f"PREC_{i}_{j}")
            row_sense.append("G")
            row_lhs.append(p[i] - big_m)
            row_rhs.append(INF)
            rows.append(sorted([(col_index[f"t{j}"], 1.0), (col_index[f"t{i}"], -1.0), (col_index[f"z_{i}_{j}"], -big_m)]))

    row_index = {rn: idx for idx, rn in enumerate(row_names)}
    model = mu.MpsModel(
        name=f"synth_sched_{'inf' if infeasible_window else 'feas'}_{seed}",
        obj_name="OBJ",
        obj_sense=1,
        col_names=col_names,
        col_index=col_index,
        obj=obj,
        lb=lb,
        ub=ub,
        is_int=is_int,
        row_names=row_names,
        row_index=row_index,
        row_sense=row_sense,
        row_lhs=row_lhs,
        row_rhs=row_rhs,
        rows=rows,
    )
    model.build_col_index()

    feas_pts: List[List[float]] = []
    if not infeasible_window:
        # Generate 200 random feasible permutations
        for _ in range(200):
            perm = list(range(n_jobs))
            rng.shuffle(perm)
            t_vals = [0.0] * n_jobs
            cur = 0.0
            for idx_job in perm:
                st_t = max(cur, r[idx_job])
                t_vals[idx_job] = st_t
                cur = st_t + p[idx_job]
            if all(t_vals[i] <= ub[i] + 1e-7 for i in range(n_jobs)):
                pos = {job: rank for rank, job in enumerate(perm)}
                z_vals = [
                    1.0 if pos[i] < pos[j] else 0.0
                    for i in range(n_jobs)
                    for j in range(n_jobs)
                    if i != j
                ]
                feas_pts.append(t_vals + z_vals)
    return model, feas_pts


def run_synthetic_verification() -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []

    # 1) Pigeonhole infeasibility proof (LP is feasible with fractional x=1/C, MIP is INFEASIBLE!)
    for seed, n_items, n_bins in [(11, 5, 4), (12, 7, 6)]:
        model = build_synth_pigeonhole_mip(seed, n_items, n_bins, infeasible=True)
        with tempfile.TemporaryDirectory(prefix="disc_s2_ph_") as td:
            p = Path(td) / f"{model.name}.mps"
            mu.write_mps(model, p)
            lp0 = mu.solve_highs(p, model, relax=True, time_limit=10.0)
            mip = mu.solve_highs(p, model, relax=False, time_limit=10.0)
            assert lp0.status == "OPTIMAL"  # LP cannot see infeasibility!
            assert mip.status == "INFEASIBLE"
            st = detect_packing_structures(model)
            proofs, gcuts = check_pigeonhole_and_capacity(model, st)
            cuts, sep_ms = separate_all(model, st, lp0.primal, gcuts)
            lp1 = mu.solve_lp_with_cuts(p, model, cuts, time_limit=10.0) if cuts else lp0
            records.append(
                {
                    "instance": model.name,
                    "true_status": mip.status,
                    "lp_before": round(lp0.obj, 4) if lp0.obj is not None else None,
                    "lp_after_status": lp1.status,
                    "lp_after": round(lp1.obj, 4) if lp1.obj is not None else None,
                    "proofs": proofs,
                    "cuts": len(cuts),
                    "checked_pts": 0,
                    "detect_ms": round(st.detect_ms, 2),
                    "sep_ms": round(sep_ms, 2),
                }
            )

    # 2) Feasible pairwise-conflict packing (clique cuts tighten LP dramatically!)
    model_pf = build_synth_pigeonhole_mip(13, n_items=5, n_bins=5, infeasible=False)
    with tempfile.TemporaryDirectory(prefix="disc_s2_pf_") as td:
        p = Path(td) / f"{model_pf.name}.mps"
        mu.write_mps(model_pf, p)
        lp0 = mu.solve_highs(p, model_pf, relax=True, time_limit=10.0)
        mip = mu.solve_highs(p, model_pf, relax=False, time_limit=10.0)
        assert lp0.status == "OPTIMAL" and mip.status == "OPTIMAL"
        st = detect_packing_structures(model_pf)
        proofs, gcuts = check_pigeonhole_and_capacity(model_pf, st)
        assert not proofs, f"False infeasibility proof on feasible instance: {proofs}"
        cuts, sep_ms = separate_all(model_pf, st, lp0.primal, gcuts)
        for c in cuts:
            assert c.is_satisfied(mip.primal, tol=1e-5), f"Cut cut off MIP opt: {c}"
        lp1 = mu.solve_lp_with_cuts(p, model_pf, cuts, time_limit=10.0)
        assert lp1.status == "OPTIMAL" and lp1.obj <= mip.obj + 1e-4
        gap0 = mip.obj - lp0.obj
        gc_pct = round(100.0 * (lp1.obj - lp0.obj) / gap0, 2) if gap0 > 1e-6 else 0.0
        records.append(
            {
                "instance": model_pf.name,
                "true_status": "OPTIMAL",
                "lp_before": round(lp0.obj, 4),
                "lp_after_status": lp1.status,
                "lp_after": round(lp1.obj, 4),
                "mip_opt": round(mip.obj, 4),
                "gap_closed_pct": gc_pct,
                "proofs": proofs,
                "cuts": len(cuts),
                "checked_pts": 1,
                "detect_ms": round(st.detect_ms, 2),
                "sep_ms": round(sep_ms, 2),
            }
        )

    # 3) Disjunctive scheduling: infeasible window proof
    model_si, _ = build_synth_disj_sched_mip(21, n_jobs=7, infeasible_window=True)
    with tempfile.TemporaryDirectory(prefix="disc_s2_si_") as td:
        p = Path(td) / f"{model_si.name}.mps"
        mu.write_mps(model_si, p)
        lp0 = mu.solve_highs(p, model_si, relax=True, time_limit=10.0)
        mip = mu.solve_highs(p, model_si, relax=False, time_limit=10.0)
        assert lp0.status == "OPTIMAL"  # Big-M LP relaxation is trivially feasible!
        assert mip.status == "INFEASIBLE"
        st = detect_packing_structures(model_si)
        proofs, gcuts = check_pigeonhole_and_capacity(model_si, st)
        assert proofs, "Expected 1D disjunctive window capacity infeasibility proof!"
        records.append(
            {
                "instance": model_si.name,
                "true_status": mip.status,
                "lp_before": round(lp0.obj, 4),
                "lp_after_status": "PROVEN_INFEASIBLE",
                "lp_after": None,
                "proofs": proofs,
                "cuts": 0,
                "checked_pts": 0,
                "detect_ms": round(st.detect_ms, 2),
                "sep_ms": 0.0,
            }
        )

    # 4) Disjunctive scheduling: feasible Queyranne + 3-cycle cuts (verify against 200 feasible schedules + MIP opt!)
    for seed, nj in [(31, 7), (32, 9)]:
        model_sf, feas_pts = build_synth_disj_sched_mip(seed, n_jobs=nj, infeasible_window=False)
        with tempfile.TemporaryDirectory(prefix="disc_s2_sf_") as td:
            p = Path(td) / f"{model_sf.name}.mps"
            mu.write_mps(model_sf, p)
            lp0 = mu.solve_highs(p, model_sf, relax=True, time_limit=10.0)
            mip = mu.solve_highs(p, model_sf, relax=False, time_limit=10.0)
            assert lp0.status == "OPTIMAL" and mip.status == "OPTIMAL"
            check_pts = [mip.primal] + feas_pts
            st = detect_packing_structures(model_sf)
            proofs, gcuts = check_pigeonhole_and_capacity(model_sf, st)
            assert not proofs, f"False infeasibility proof: {proofs}"

            all_cuts: List[Cut] = []
            cur_x = lp0.primal
            cur_obj = lp0.obj
            total_sep_ms = 0.0
            for _ in range(4):
                new_cuts, sep_ms = separate_all(model_sf, st, cur_x, gcuts)
                total_sep_ms += sep_ms
                if not new_cuts:
                    break
                for c in new_cuts:
                    for pt in check_pts:
                        if c.violation(pt) > 1e-5:
                            raise AssertionError(f"INVALID CUT on {model_sf.name} ({c.family}): viol={c.violation(pt)}")
                all_cuts = deduplicate_cuts(all_cuts + new_cuts)
                lp_k = mu.solve_lp_with_cuts(p, model_sf, all_cuts, time_limit=10.0)
                assert lp_k.status == "OPTIMAL" and lp_k.obj <= mip.obj + 1e-4
                if lp_k.obj - cur_obj < 1e-5:
                    cur_obj = lp_k.obj
                    break
                cur_obj = lp_k.obj
                cur_x = lp_k.primal

            gap0 = mip.obj - lp0.obj
            gc_pct = round(100.0 * (cur_obj - lp0.obj) / gap0, 2) if gap0 > 1e-6 else 0.0
            fam_counts: Dict[str, int] = defaultdict(int)
            for c in all_cuts:
                fam_counts[c.family] += 1
            records.append(
                {
                    "instance": model_sf.name,
                    "true_status": "OPTIMAL",
                    "lp_before": round(lp0.obj, 4),
                    "lp_after_status": "OPTIMAL",
                    "lp_after": round(cur_obj, 4),
                    "mip_opt": round(mip.obj, 4),
                    "gap_closed_pct": gc_pct,
                    "proofs": [],
                    "cuts": len(all_cuts),
                    "checked_pts": len(check_pts),
                    "detect_ms": round(st.detect_ms, 2),
                    "sep_ms": round(total_sep_ms, 2),
                    "families": dict(fam_counts),
                }
            )
    return records


# ---------------------------------------------------------------------------
# 5. Tier 2 Cached MIPLIB Scan
# ---------------------------------------------------------------------------

TIER2_PACKING_SAMPLE = [
    # Disjunctive scheduling / ordering / packing family
    "neos-3046615-murg",
    "supportcase26",
    "neos-5107597-kakapo",
    "timtab1",
    "ic97_potential",
    "lectsched-5-obj",
    "graphdraw-domain",
    "neos-4338804-snowy",
    "fhnw-binpack4-4",
    "fhnw-binpack4-48",
    "glass4",
    # Assignment / coloring / scheduling conflict-clique family
    "drayage-25-23",
    "csched008",
    "nursesched-sprint02",
    "chromaticindex512-7",
    "assign1-5-8",
    "neos-1582420",
    "bnatt500",
    # Absent-structure controls (verifying cheap fallback cost)
    "gen-ip002",
    "mas76",
]


def evaluate_miplib_instance(
    name: str,
    cache_dir: Path,
    solu: Dict[str, Tuple[str, Optional[float]]],
    max_rounds: int = 3,
) -> Dict[str, object]:
    mps_path = cache_dir / f"{name}.mps.gz"
    model = mu.parse_mps(mps_path)
    st = detect_packing_structures(model)
    t_ph = time.perf_counter()
    proofs, gcuts = check_pigeonhole_and_capacity(model, st)
    ph_ms = (time.perf_counter() - t_ph) * 1000.0

    tag, z_opt = solu.get(name, ("?", None))
    # Soundness guard: NEVER emit a false infeasibility proof on a known feasible/optimal instance!
    if proofs and tag in ("=opt=", "=best=", "=feas="):
        raise AssertionError(f"FALSE INFEASIBILITY PROOF on {name} (solu={tag}:{z_opt}): {proofs}")

    n_conf_edges = sum(len(s) for s in st.conflicts.values()) // 2
    lp0 = mu.solve_highs(mps_path, model, relax=True, time_limit=10.0)
    if lp0.status != "OPTIMAL" or lp0.obj is None or lp0.primal is None:
        return {
            "instance": name,
            "m": model.num_rows,
            "n": model.num_cols,
            "conf_edges": n_conf_edges,
            "base_clq": len(st.base_cliques),
            "covers": len(st.cover_sets),
            "disj_edges": len(st.disj_edges),
            "disj_jobs": len(st.disj_job_adj),
            "lp_status": lp0.status,
            "lp_after_status": lp0.status,
            "solu_tag": tag,
            "solu": round(z_opt, 4) if z_opt is not None else None,
            "proofs": proofs,
            "detect_ms": round(st.detect_ms + ph_ms, 2),
        }

    all_cuts: List[Cut] = []
    cur_x = lp0.primal
    cur_obj = lp0.obj
    cur_status = lp0.status
    total_sep_ms = 0.0
    rounds = 0

    for _ in range(max_rounds):
        new_cuts, sep_ms = separate_all(model, st, cur_x, gcuts)
        total_sep_ms += sep_ms
        if not new_cuts:
            break
        all_cuts = deduplicate_cuts(all_cuts + new_cuts)
        rounds += 1
        lp_k = mu.solve_lp_with_cuts(mps_path, model, all_cuts, time_limit=15.0)
        cur_status = lp_k.status
        if lp_k.status == "INFEASIBLE":
            if tag in ("=opt=", "=best=", "=feas="):
                raise AssertionError(f"SOUNDNESS FAILURE on {name}: LP became INFEASIBLE on known {tag}!")
            break
        if lp_k.status != "OPTIMAL" or lp_k.obj is None or lp_k.primal is None:
            break
        if z_opt is not None and tag in ("=opt=", "=best="):
            if model.obj_sense > 0 and lp_k.obj > z_opt + 1e-3 * max(1.0, abs(z_opt)):
                raise AssertionError(f"SOUNDNESS FAILURE on {name}: lp_after={lp_k.obj} > solu={z_opt}!")
        gain = lp_k.obj - cur_obj
        cur_obj = lp_k.obj
        cur_x = lp_k.primal
        if gain < 1e-5 * max(1.0, abs(cur_obj)):
            break

    gap_closed: Optional[float] = None
    if z_opt is not None and tag in ("=opt=", "=best=") and cur_status == "OPTIMAL":
        gap0 = z_opt - lp0.obj
        gap_closed = round(100.0 * (cur_obj - lp0.obj) / gap0, 2) if gap0 > 1e-6 else 0.0

    fam_counts: Dict[str, int] = defaultdict(int)
    for c in all_cuts:
        fam_counts[c.family] += 1

    n_conf_edges = sum(len(s) for s in st.conflicts.values()) // 2
    return {
        "instance": name,
        "m": model.num_rows,
        "n": model.num_cols,
        "conf_edges": n_conf_edges,
        "base_clq": len(st.base_cliques),
        "covers": len(st.cover_sets),
        "disj_edges": len(st.disj_edges),
        "disj_jobs": len(st.disj_job_adj),
        "proofs": proofs,
        "cuts": len(all_cuts),
        "rounds": rounds,
        "lp_before": round(lp0.obj, 4),
        "lp_after": round(cur_obj, 4) if cur_status == "OPTIMAL" else None,
        "lp_after_status": cur_status,
        "solu_tag": tag,
        "solu": round(z_opt, 4) if z_opt is not None else None,
        "gap_closed_pct": gap_closed,
        "detect_ms": round(st.detect_ms + ph_ms, 2),
        "sep_ms": round(total_sep_ms, 2),
        "families": dict(fam_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Discovery Study 2: Conflict-Clique Capacity & Disjunctive Proofs")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--max-rounds", type=int, default=3)
    args = parser.parse_args()

    print("=== Synthetic Verification Suite (Independent of MIPLIB) ===")
    synth_res = run_synthetic_verification()
    for r in synth_res:
        print(
            f"  {r['instance']:22s} true={r['true_status']:10s} lp0={str(r['lp_before']):>8s} "
            f"lp1={str(r.get('lp_after')):>8s}({r['lp_after_status']}) "
            f"gapCls={str(r.get('gap_closed_pct', '-')):>6s}% cuts={r['cuts']:3d} "
            f"proofs={r['proofs']} det={r['detect_ms']:.2f}ms sep={r['sep_ms']:.2f}ms"
        )

    print("\n=== Tier 2 Cached MIPLIB Scan (Zero Instance Hardcoding) ===")
    cache_dir = mu.default_cache_dir()
    solu = mu.load_solu()
    miplib_res: List[Dict[str, object]] = []
    print(
        f"{'Instance':22s} {'ConfE':>7s} {'BClq':>5s} {'DisjE':>5s} {'Cuts':>5s} "
        f"{'LP_before':>12s} {'LP_after':>12s} {'SOLU':>12s} {'GapCls%':>8s} {'DetMs':>7s} {'SepMs':>7s}"
    )
    for name in TIER2_PACKING_SAMPLE:
        if not (cache_dir / f"{name}.mps.gz").is_file():
            continue
        rec = evaluate_miplib_instance(name, cache_dir, solu, max_rounds=args.max_rounds)
        miplib_res.append(rec)
        g_str = f"{rec['gap_closed_pct']:7.2f}%" if rec.get("gap_closed_pct") is not None else "     n/a"
        s_str = f"{rec['solu']:12.2f}" if rec.get("solu") is not None else f"{rec.get('solu_tag','?'):>12s}"
        lp0_s = f"{rec['lp_before']:12.2f}" if rec.get("lp_before") is not None else "         n/a"
        lp1_s = f"{rec['lp_after']:12.2f}" if rec.get("lp_after") is not None else f"{rec.get('lp_after_status','n/a'):>12s}"
        print(
            f"{name:22s} {rec.get('conf_edges',0):7d} {rec.get('base_clq',0):5d} {rec.get('disj_edges',0):5d} "
            f"{rec.get('cuts',0):5d} {lp0_s} {lp1_s} {s_str} {g_str} "
            f"{rec.get('detect_ms',0):7.2f} {rec.get('sep_ms',0):7.2f}"
        )

    n_det = sum(1 for r in miplib_res if (r.get("conf_edges", 0) or r.get("disj_edges", 0)))
    n_imp = sum(1 for r in miplib_res if (r.get("gap_closed_pct") or 0.0) > 0.1 or r.get("proofs"))
    print(f"\nSummary: scanned={len(miplib_res)}, detected_structure={n_det}, improved_or_proven={n_imp}")

    if args.json_out is not None:
        args.json_out.write_text(json.dumps({"synthetic": synth_res, "miplib": miplib_res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
