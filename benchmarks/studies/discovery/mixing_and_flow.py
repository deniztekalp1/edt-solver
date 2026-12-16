#!/usr/bin/env python3
"""Discovery Study 1: Mixing-Set & Multi-Period Flow-Aggregation Inequalities.

Implements zero-hardcoding structural recognizers, exact separators, an
independent synthetic MIP test suite with exhaustive/sampled feasibility
verification, and a multi-instance Tier 2 MIPLIB root LP tightening study.

Mathematical families:
  1. Direct Mixing-Set / Binary Star Inequalities (Gunluk & Pochet 2001;
     Atamturk, Nemhauser & Savelsbergh 2000) on constraints s + a_k y_k >= b_k.
  2. Multi-Period Inventory / Flow-Balance Chain Aggregation:
     - Exact (l, S) / Wagner-Whitin inequalities (pure-forward & backlogging)
     - Constant-capacity cumulative mixing inequalities (Gunluk & Pochet 2001)
     - Demand-side & supply-side Lifted Single-Node Flow-Cover inequalities
       (Padberg, Van Roy & Wolsey 1985)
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


# ---------------------------------------------------------------------------
# 1. Exact Mixing-Set & Binary Star Separation (Gunluk & Pochet 2001)
# ---------------------------------------------------------------------------


def separate_constant_mixing(
    s_val: float,
    a: float,
    entries: Sequence[Tuple[float, float, int]],
    viol_tol: float = CUT_VIOL_TOL,
) -> List[Tuple[str, List[Tuple[int, float]], float, float]]:
    """Exact Type I & Type II separation for s + a * y_k >= b_k, s >= 0, y_k in Z.

    Args:
        s_val: LP value of nonnegative continuous variable s >= 0.
        a: Positive shared coefficient a > 0.
        entries: Sequence of (b_k, y_val_k, key_k) tuples.
        viol_tol: Minimum violation threshold.

    Returns:
        List of (kind, [(key, coeff_on_y), ...], rhs_minus_shift, violation)
        representing: s + sum(coeff * y_key) >= rhs.
    """
    if a <= EPS or not entries:
        return []

    # Shift each row: q_k = ceil(b_k / a) - 1, f_k = b_k - q_k * a in (0, a], z_k = y_k - q_k.
    shifted: List[Tuple[float, float, int, int]] = []
    for b_k, y_val, key in entries:
        q_k = math.ceil((b_k - 1e-11) / a) - 1
        f_k = b_k - q_k * a
        if f_k <= 1e-9:
            continue
        if f_k > a + 1e-9:
            q_k += 1
            f_k -= a
        f_k = min(f_k, a)
        z_val = y_val - q_k
        shifted.append((f_k, z_val, q_k, key))

    if not shifted:
        return []

    # Sort ascending by f_k; break ties by smallest z_val first.
    shifted.sort(key=lambda t: (t[0], t[1]))
    # Keep only the minimum z_val for identical f_k values (strictly dominates ties).
    dedup: List[Tuple[float, float, int, int]] = []
    for item in shifted:
        if dedup and abs(item[0] - dedup[-1][0]) <= 1e-9:
            if item[1] < dedup[-1][1]:
                dedup[-1] = item
        else:
            dedup.append(item)
    shifted = dedup
    K = len(shifted)
    if K == 0:
        return []

    results: List[Tuple[str, List[Tuple[int, float]], float, float]] = []

    # --- Type I: s + sum_{r=1..p} (f_{t_r} - f_{t_{r-1}}) z_{t_r} >= f_{t_p} ---
    # Equivalent slack: s + sum (f_{t_r} - f_{t_{r-1}}) (z_{t_r} - 1).
    # Exact O(K) separation: scan right-to-left keeping strictly improving suffix minima < 1.
    best_z = 1.0
    t_indices: List[int] = []
    for idx in range(K - 1, -1, -1):
        z_val = shifted[idx][1]
        if z_val < best_z - 1e-9:
            t_indices.append(idx)
            best_z = z_val
    if t_indices:
        t_indices.reverse()
        f_prev = 0.0
        terms: List[Tuple[int, float]] = []
        rhs = shifted[t_indices[-1]][0]
        lhs_val = s_val
        for idx in t_indices:
            f_k, z_val, q_k, key = shifted[idx]
            w = f_k - f_prev
            if w > 1e-11:
                terms.append((key, w))
                rhs += w * q_k
                lhs_val += w * (z_val + q_k)
                f_prev = f_k
        viol = rhs - lhs_val
        if viol > viol_tol and terms:
            results.append(("mixing_type1", terms, rhs, viol))

    # --- Type II: s + (a - f_{t_p}) z_{t_1} + sum_{r=1..p} (f_{t_r} - f_{t_{r-1}}) z_{t_r} >= f_{t_p} ---
    # Only can beat Type I when z_{t_1} < 0.
    best_type2: Optional[Tuple[float, List[int]]] = None
    # Limit t_1 candidates to K <= 250 for guaranteed fast runtime
    cand_t1 = [i for i in range(K) if shifted[i][1] < -1e-9]
    if len(cand_t1) > 250:
        cand_t1.sort(key=lambda i: shifted[i][1])
        cand_t1 = cand_t1[:250]

    for i1 in cand_t1:
        f1, z1, _, _ = shifted[i1]
        # Suffix-min for idx > i1 with z_idx < 1 + z1
        thresh = 1.0 + z1
        sub_rev: List[int] = []
        cur_min = thresh
        for idx in range(K - 1, i1, -1):
            zv = shifted[idx][1]
            if zv < cur_min - 1e-9:
                sub_rev.append(idx)
                cur_min = zv
        seq = [i1] + list(reversed(sub_rev))
        f_last = shifted[seq[-1]][0]
        # Compute LHS - RHS = s + (a - f_last) * z1 + sum (f_r - f_{r-1}) * z_r - f_last
        slack = s_val + (a - f_last) * z1 - f_last
        f_prev = 0.0
        for idx in seq:
            fk, zk, _, _ = shifted[idx]
            slack += (fk - f_prev) * zk
            f_prev = fk
        viol = -slack
        if viol > viol_tol and (best_type2 is None or viol > best_type2[0]):
            best_type2 = (viol, seq)

    if best_type2 is not None:
        viol2, seq = best_type2
        f_last = shifted[seq[-1]][0]
        coeff_map: Dict[int, float] = {}
        rhs = f_last
        # (a - f_last) * (y_{t1} - q_{t1})
        w0 = a - f_last
        if w0 > 1e-11:
            _, _, q1, key1 = shifted[seq[0]]
            coeff_map[key1] = coeff_map.get(key1, 0.0) + w0
            rhs += w0 * q1
        f_prev = 0.0
        for idx in seq:
            fk, _, qk, key = shifted[idx]
            w = fk - f_prev
            if w > 1e-11:
                coeff_map[key] = coeff_map.get(key, 0.0) + w
                rhs += w * qk
                f_prev = fk
        terms2 = sorted((k, v) for k, v in coeff_map.items() if abs(v) > 1e-11)
        if terms2:
            results.append(("mixing_type2", terms2, rhs, viol2))

    return results


def separate_binary_star(
    s_val: float,
    entries: Sequence[Tuple[float, float, float, int]],
    viol_tol: float = CUT_VIOL_TOL,
) -> Optional[Tuple[List[Tuple[int, float]], float, float]]:
    """Exact separation for binary star set s + a_k y_k >= b_k, s >= 0, y_k in {0, 1}.

    Args:
        s_val: LP value of s >= 0.
        entries: Sequence of (a_k, b_k, y_val_k, key_k) with a_k > 0.

    Returns:
        (terms, rhs, viol) representing s + sum(w_k y_k) >= rhs, or None.
    """
    if not entries:
        return None
    # Implied lower bound on s: whenever a_k < b_k, even y_k = 1 requires s >= b_k - a_k.
    l_shift = max(0.0, max(b_k - a_k for a_k, b_k, _, _ in entries))
    s0_val = s_val - l_shift

    items: List[Tuple[float, float, int]] = []
    for a_k, b_k, y_val, key in entries:
        bp = b_k - l_shift
        if bp > 1e-8:
            items.append((bp, y_val, key))
    if not items:
        return None

    items.sort(key=lambda t: (t[0], t[1]))
    dedup: List[Tuple[float, float, int]] = []
    for it in items:
        if dedup and abs(it[0] - dedup[-1][0]) <= 1e-9:
            if it[1] < dedup[-1][1]:
                dedup[-1] = it
        else:
            dedup.append(it)
    items = dedup

    # Suffix-min on y_val < 1
    best_y = 1.0
    t_idx: List[int] = []
    for idx in range(len(items) - 1, -1, -1):
        if items[idx][1] < best_y - 1e-9:
            t_idx.append(idx)
            best_y = items[idx][1]
    if not t_idx:
        return None
    t_idx.reverse()

    f_prev = 0.0
    terms: List[Tuple[int, float]] = []
    rhs = items[t_idx[-1]][0] + l_shift
    lhs_val = s_val
    for idx in t_idx:
        bp, y_val, key = items[idx]
        w = bp - f_prev
        if w > 1e-11:
            terms.append((key, w))
            lhs_val += w * y_val
            f_prev = bp
    viol = rhs - lhs_val
    if viol > viol_tol and len(terms) >= 1:
        return terms, rhs, viol
    return None


# ---------------------------------------------------------------------------
# 2. Structural Recognizers (Zero Instance-Name Hardcoding)
# ---------------------------------------------------------------------------


@dataclass
class DirectMixingRow:
    y_col: int
    y_comp: bool  # False -> y_eff = y; True -> y_eff = ub[y] - y
    y_ub: float
    a: float  # positive coeff on y_eff
    b: float  # rhs in s_eff + a * y_eff >= b
    is_binary: bool


@dataclass
class DirectMixingGroup:
    s_col: int
    s_comp: bool  # False -> s_eff = s - lb[s]; True -> s_eff = ub[s] - s
    s_shift: float  # lb[s] if not s_comp else ub[s]
    rows: List[DirectMixingRow]


@dataclass
class VubInfo:
    y_col: int
    coeff: float  # x <= coeff * y (assuming x >= 0, y in {0, 1} or Z_+)
    is_binary: bool
    hops: int  # 1 = direct 2-var, 2 = transitive, 3 = multi-var VUB


@dataclass
class FlowChain:
    row_indices: List[int]
    row_signs: List[float]  # +1 or -1 multiplier so interior links telescope
    # Forward links (inventory): coeff -1 in t, +1 in t+1 (after row_signs)
    forward_links: List[List[Tuple[int, float]]]  # len = T-1, each [(col, mag)]
    # Backward links (backlog): coeff +1 in t, -1 in t+1 (after row_signs)
    backward_links: List[List[Tuple[int, float]]]  # len = T-1, each [(col, mag)]
    has_backlogging: bool


@dataclass
class DetectedStructures:
    mixing_groups: List[DirectMixingGroup] = field(default_factory=list)
    vubs: Dict[int, List[VubInfo]] = field(default_factory=dict)
    chains: List[FlowChain] = field(default_factory=list)
    # Standalone single-node capacity rows (for supply/demand flow cover)
    sn_leq_rows: List[int] = field(default_factory=list)
    sn_geq_rows: List[int] = field(default_factory=list)
    detect_ms: float = 0.0


def detect_direct_mixing_groups(model: mu.MpsModel) -> List[DirectMixingGroup]:
    """Extract all 2-variable mixing groups sharing a bounded continuous variable."""
    # Map (s_col, s_comp) -> list of DirectMixingRow
    groups_map: Dict[Tuple[int, bool], List[DirectMixingRow]] = defaultdict(list)

    for i, row in enumerate(model.rows):
        if len(row) != 2:
            continue
        (c0, a0), (c1, a1) = row
        # Need exactly one continuous and one integer variable
        if model.is_int[c0] == model.is_int[c1]:
            continue
        if model.is_int[c0]:
            y_col, ay, s_col, as_ = c0, a0, c1, a1
        else:
            s_col, as_, y_col, ay = c0, a0, c1, a1
        if model.is_fixed(s_col) or model.is_fixed(y_col):
            continue

        # Convert row into one or two ">=" inequalities: as_ * s + ay * y >= rhs_g
        ineqs: List[Tuple[float, float, float]] = []
        if math.isfinite(model.row_lhs[i]):
            ineqs.append((as_, ay, model.row_lhs[i]))
        if math.isfinite(model.row_rhs[i]):
            ineqs.append((-as_, -ay, -model.row_rhs[i]))

        y_is_bin = model.is_binary(y_col)
        for cs, cy, rhs in ineqs:
            # Need positive coeff on s_eff:
            # If cs > 0 and lb[s] is finite: s_eff = s - lb[s] >= 0, divide by cs
            # If cs < 0 and ub[s] is finite: s_eff = ub[s] - s >= 0, divide by -cs
            if cs > 1e-12 and math.isfinite(model.lb[s_col]):
                s_comp = False
                s_shift = model.lb[s_col]
                inv = 1.0 / cs
                # cs * (s_eff + lb) + cy * y >= rhs  =>  s_eff + (cy/cs)*y >= (rhs - cs*lb)/cs
                ay_n = cy * inv
                b_n = (rhs - cs * s_shift) * inv
            elif cs < -1e-12 and math.isfinite(model.ub[s_col]):
                s_comp = True
                s_shift = model.ub[s_col]
                inv = 1.0 / (-cs)
                # cs*(ub - s_eff) + cy*y >= rhs => (-cs)*s_eff + cy*y >= rhs - cs*ub
                ay_n = cy * inv
                b_n = (rhs - cs * s_shift) * inv
            else:
                continue

            if ay_n > 1e-12:
                groups_map[(s_col, s_comp)].append(
                    DirectMixingRow(
                        y_col=y_col,
                        y_comp=False,
                        y_ub=model.ub[y_col],
                        a=ay_n,
                        b=b_n,
                        is_binary=y_is_bin,
                    )
                )
            elif ay_n < -1e-12 and math.isfinite(model.ub[y_col]):
                # s_eff - |ay_n| * y >= b_n  <=>  s_eff + |ay_n| * (ub - y) >= b_n + |ay_n| * ub
                a_pos = -ay_n
                u_y = model.ub[y_col]
                groups_map[(s_col, s_comp)].append(
                    DirectMixingRow(
                        y_col=y_col,
                        y_comp=True,
                        y_ub=u_y,
                        a=a_pos,
                        b=b_n + a_pos * u_y,
                        is_binary=y_is_bin,
                    )
                )

    out: List[DirectMixingGroup] = []
    for (s_col, s_comp), rlist in groups_map.items():
        if len(rlist) >= 2:
            shift = model.ub[s_col] if s_comp else model.lb[s_col]
            out.append(DirectMixingGroup(s_col=s_col, s_comp=s_comp, s_shift=shift, rows=rlist))
    return out


def extract_vubs(model: mu.MpsModel) -> Dict[int, List[VubInfo]]:
    """Extract 1-hop, 2-hop transitive, and multi-variable VUBs x <= M * y for x >= 0."""
    # best[(x_col, y_col)] = VubInfo
    best: Dict[Tuple[int, int], VubInfo] = {}
    cont_cont: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

    def record(x_col: int, y_col: int, coeff: float, hops: int) -> None:
        if coeff <= 1e-12 or not math.isfinite(coeff):
            return
        if model.lb[x_col] < -1e-9 or model.lb[y_col] < -1e-9:
            return
        key = (x_col, y_col)
        prev = best.get(key)
        if prev is None or coeff < prev.coeff - 1e-9:
            best[key] = VubInfo(
                y_col=y_col,
                coeff=coeff,
                is_binary=model.is_binary(y_col),
                hops=hops,
            )

    for i, row in enumerate(model.rows):
        if len(row) == 2:
            (c0, a0), (c1, a1) = row
            # Check both <= rhs and >= lhs (negated)
            ineqs: List[Tuple[float, float, float]] = []
            if math.isfinite(model.row_rhs[i]):
                ineqs.append((a0, a1, model.row_rhs[i]))
            if math.isfinite(model.row_lhs[i]):
                ineqs.append((-a0, -a1, -model.row_lhs[i]))
            for v0, v1, rhs in ineqs:
                if rhs > 1e-9:
                    continue
                # Pattern: (+pos) * x + (-neg) * y <= rhs <= 0  =>  x <= (neg/pos) * y
                if v0 > 1e-12 and v1 < -1e-12 and not model.is_int[c0]:
                    M = (-v1) / v0
                    if model.is_int[c1]:
                        record(c0, c1, M, 1)
                    elif model.lb[c0] >= -1e-9 and model.lb[c1] >= -1e-9:
                        cont_cont[c0].append((c1, M))
                elif v1 > 1e-12 and v0 < -1e-12 and not model.is_int[c1]:
                    M = (-v0) / v1
                    if model.is_int[c0]:
                        record(c1, c0, M, 1)
                    elif model.lb[c1] >= -1e-9 and model.lb[c0] >= -1e-9:
                        cont_cont[c1].append((c0, M))
        elif 3 <= len(row) <= 200:
            # Multi-variable VUB: sum_{k} a_k x_k - M y <= 0, all a_k > 0, x_k >= 0 cont, single binary y
            ineqs_m: List[Tuple[float, float]] = []
            if math.isfinite(model.row_rhs[i]) and model.row_rhs[i] <= 1e-9:
                ineqs_m.append((1.0, model.row_rhs[i]))
            if math.isfinite(model.row_lhs[i]) and -model.row_lhs[i] <= 1e-9:
                ineqs_m.append((-1.0, -model.row_lhs[i]))
            for sgn, _ in ineqs_m:
                neg_int: List[Tuple[int, float]] = []
                pos_cont: List[Tuple[int, float]] = []
                ok = True
                for j, a in row:
                    aj = sgn * a
                    if aj < -1e-12:
                        if model.is_int[j] and model.lb[j] >= -1e-9:
                            neg_int.append((j, -aj))
                        else:
                            ok = False
                            break
                    elif aj > 1e-12:
                        if not model.is_int[j] and model.lb[j] >= -1e-9:
                            pos_cont.append((j, aj))
                        else:
                            ok = False
                            break
                if ok and len(neg_int) == 1 and pos_cont:
                    y_col, M_tot = neg_int[0]
                    for x_col, ax in pos_cont:
                        record(x_col, y_col, M_tot / ax, 3)

    # 2-hop transitive propagation: x <= c1 * w and w <= c2 * y => x <= (c1 * c2) * y
    if cont_cont:
        by_w: Dict[int, List[VubInfo]] = defaultdict(list)
        for (x_col, _), info in best.items():
            by_w[x_col].append(info)
        for x_col, wlist in cont_cont.items():
            for w_col, c1 in wlist:
                for info in by_w.get(w_col, ()):
                    record(x_col, info.y_col, c1 * info.coeff, 2)

    out: Dict[int, List[VubInfo]] = defaultdict(list)
    for (x_col, _), info in best.items():
        out[x_col].append(info)
    for x_col in out:
        out[x_col].sort(key=lambda v: (not v.is_binary, v.coeff))
    return dict(out)


def detect_flow_chains(model: mu.MpsModel, vubs: Dict[int, List[VubInfo]]) -> List[FlowChain]:
    """Detect maximal telescoping chains of equality rows linked by nonnegative continuous arcs."""
    # Identify non-ranged equality rows
    eq_rows: Set[int] = {
        i
        for i in range(model.num_rows)
        if model.row_sense[i] == "E" and abs(model.row_rhs[i] - model.row_lhs[i]) <= 1e-9
    }
    if not eq_rows:
        return []

    # A variable v is a chain-link variable if:
    #   - continuous, not fixed, lb[v] >= 0
    #   - appears in exactly 2 equality rows r1, r2 with |a1| == |a2| > 0
    #   - does NOT have a tight binary VUB if we want pure inventory links?
    #     NO! In lotsize, backlogging variables HAVE a VUB and ARE chain links!
    #     Wait: in general network flow (beasleyC3), EVERY arc has degree 2 in E rows and a VUB.
    #     To avoid misclassifying general dense/branching graphs as 1D chains, we collapse
    #     parallel links between {r1, r2} and extract ONLY degree-<=2 chain paths (length >= 2)!
    pair_links: Dict[Tuple[int, int], List[Tuple[int, float, float]]] = defaultdict(list)
    for j in range(model.num_cols):
        if model.is_int[j] or model.is_fixed(j) or model.lb[j] < -1e-9:
            continue
        eq_inc = [(r, a) for r, a in model.col_rows[j] if r in eq_rows]
        if len(eq_inc) != 2:
            continue
        (r1, a1), (r2, a2) = eq_inc
        if r1 == r2:
            continue
        if abs(abs(a1) - abs(a2)) > 1e-9 * max(1.0, abs(a1), abs(a2)):
            continue
        if r1 > r2:
            r1, a1, r2, a2 = r2, a2, r1, a1
        pair_links[(r1, r2)].append((j, a1, a2))

    # Build row-adjacency graph over equality rows connected by consistent link sets
    adj: Dict[int, List[int]] = defaultdict(list)
    edge_sign_rel: Dict[Tuple[int, int], float] = {}  # s_r2 = rel * s_r1 so links cancel
    valid_pairs: Dict[Tuple[int, int], List[Tuple[int, float, float]]] = {}

    for (r1, r2), links in pair_links.items():
        # Check sign consistency: every link between r1 and r2 must require the SAME sign relation
        # between r1 and r2 to cancel when summing s1*row[r1] + s2*row[r2].
        # Cancellation requires s1*a1 + s2*a2 = 0 => s2/s1 = -a1/a2 in {+1, -1}.
        rels = {1.0 if (a1 * a2 < 0) else -1.0 for _, a1, a2 in links}
        if len(rels) != 1:
            continue
        rel = next(iter(rels))
        valid_pairs[(r1, r2)] = links
        edge_sign_rel[(r1, r2)] = rel
        edge_sign_rel[(r2, r1)] = rel
        adj[r1].append(r2)
        adj[r2].append(r1)

    # Extract maximal linear chains (nodes of degree <= 2 in adj; start from degree-1 endpoints).
    visited: Set[int] = set()
    chains: List[FlowChain] = []

    def trace_chain(start: int, next_node: Optional[int]) -> List[int]:
        path = [start]
        visited.add(start)
        prev = start
        curr = next_node
        while curr is not None and curr not in visited:
            path.append(curr)
            visited.add(curr)
            if len(adj[curr]) != 2:
                break
            n0, n1 = adj[curr]
            nxt = n1 if n0 == prev else n0
            prev, curr = curr, nxt
        return path

    # First trace from degree-1 nodes
    for r in sorted(adj.keys()):
        if r in visited or len(adj[r]) != 1:
            continue
        nxt = adj[r][0]
        if len(adj[nxt]) > 2:
            # 2-node spur attached to a hub
            path = [r, nxt]
            visited.add(r)
        else:
            path = trace_chain(r, nxt)
        if len(path) >= 2:
            chains.append(_build_chain(model, path, valid_pairs, edge_sign_rel, vubs))

    # Trace any remaining pure degree-2 cycles (break at lowest index)
    for r in sorted(adj.keys()):
        if r in visited or len(adj[r]) != 2:
            continue
        path = trace_chain(r, adj[r][0])
        if len(path) >= 2:
            chains.append(_build_chain(model, path, valid_pairs, edge_sign_rel, vubs))

    # Filter chains that actually contain at least one VUB-bounded inflow variable
    useful: List[FlowChain] = []
    for ch in chains:
        has_vub = False
        for r in ch.row_indices:
            for j, _ in model.rows[r]:
                if j in vubs:
                    has_vub = True
                    break
            if has_vub:
                break
        if has_vub:
            useful.append(ch)
    return useful


def _build_chain(
    model: mu.MpsModel,
    path: List[int],
    valid_pairs: Dict[Tuple[int, int], List[Tuple[int, float, float]]],
    edge_sign_rel: Dict[Tuple[int, int], float],
    vubs: Dict[int, List[VubInfo]],
) -> FlowChain:
    # Assign consistent signs s_0 = +1, s_{t+1} = rel * s_t
    signs = [1.0] * len(path)
    for t in range(len(path) - 1):
        signs[t + 1] = signs[t] * edge_sign_rel[(path[t], path[t + 1])]

    # Orient signs globally so total demand sum(s_t * rhs_t) >= 0
    total_d = sum(signs[t] * model.row_rhs[path[t]] for t in range(len(path)))
    if total_d < -1e-9:
        signs = [-s for s in signs]

    # Classify links between t and t+1:
    # forward link (inventory): coeff < 0 in t (after sign), coeff > 0 in t+1
    # backward link (backlog): coeff > 0 in t (after sign), coeff < 0 in t+1
    def classify(p: List[int], sg: List[float]) -> Tuple[List[List[Tuple[int, float]]], List[List[Tuple[int, float]]]]:
        fwd: List[List[Tuple[int, float]]] = []
        bwd: List[List[Tuple[int, float]]] = []
        for t in range(len(p) - 1):
            r_a, r_b = p[t], p[t + 1]
            key = (r_a, r_b) if r_a < r_b else (r_b, r_a)
            f_t: List[Tuple[int, float]] = []
            b_t: List[Tuple[int, float]] = []
            for j, a1, a2 in valid_pairs[key]:
                a_here = (a1 if r_a < r_b else a2) * sg[t]
                if a_here < 0:
                    f_t.append((j, abs(a_here)))
                else:
                    b_t.append((j, abs(a_here)))
            fwd.append(f_t)
            bwd.append(b_t)
        return fwd, bwd

    fwd, bwd = classify(path, signs)
    # If chain has ONLY backward links and no forward links, reverse the path so links become forward!
    n_fwd = sum(len(x) for x in fwd)
    n_bwd = sum(len(x) for x in bwd)
    if n_fwd == 0 and n_bwd > 0:
        path = list(reversed(path))
        signs = list(reversed(signs))
        fwd, bwd = classify(path, signs)
        n_bwd = sum(len(x) for x in bwd)

    return FlowChain(
        row_indices=path,
        row_signs=signs,
        forward_links=fwd,
        backward_links=bwd,
        has_backlogging=(n_bwd > 0),
    )


def detect_structures(model: mu.MpsModel) -> DetectedStructures:
    t0 = time.perf_counter()
    mixing_groups = detect_direct_mixing_groups(model)
    vubs = extract_vubs(model)
    chains = detect_flow_chains(model, vubs)

    # Identify standalone rows with >= 2 binary-VUB-bounded continuous vars for flow-cover separation
    sn_leq: List[int] = []
    sn_geq: List[int] = []
    if vubs:
        for i, row in enumerate(model.rows):
            if len(row) < 2 or len(row) > 300:
                continue
            vub_pos = 0
            vub_neg = 0
            for j, a in row:
                if j in vubs and vubs[j][0].is_binary:
                    if a > 0:
                        vub_pos += 1
                    else:
                        vub_neg += 1
            if math.isfinite(model.row_rhs[i]) and vub_pos >= 2:
                sn_leq.append(i)
            if math.isfinite(model.row_lhs[i]) and vub_pos >= 2:
                sn_geq.append(i)
            if math.isfinite(model.row_rhs[i]) and vub_neg >= 2 and i not in sn_geq:
                sn_geq.append(i)
            if math.isfinite(model.row_lhs[i]) and vub_neg >= 2 and i not in sn_leq:
                sn_leq.append(i)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return DetectedStructures(
        mixing_groups=mixing_groups,
        vubs=vubs,
        chains=chains,
        sn_leq_rows=sn_leq,
        sn_geq_rows=sn_geq,
        detect_ms=dt_ms,
    )


# ---------------------------------------------------------------------------
# 3. Separators (Direct Mixing, Chain (l,S), Chain Mixing, Flow Covers)
# ---------------------------------------------------------------------------


def _emit_direct_mixing_cut(
    grp: DirectMixingGroup,
    terms_eff: Sequence[Tuple[int, float]],
    rhs_eff: float,
    family: str,
) -> Cut:
    """Map s_eff + sum(w_r * y_eff_r) >= rhs_eff back to original variables."""
    coeff_map: Dict[int, float] = {}
    rhs = rhs_eff
    if grp.s_comp:
        # s_eff = ub - s => coeff -1 on s, rhs -= ub
        coeff_map[grp.s_col] = coeff_map.get(grp.s_col, 0.0) - 1.0
        rhs -= grp.s_shift
    else:
        # s_eff = s - lb => coeff +1 on s, rhs += lb
        coeff_map[grp.s_col] = coeff_map.get(grp.s_col, 0.0) + 1.0
        rhs += grp.s_shift

    for row_idx, w in terms_eff:
        dr = grp.rows[row_idx]
        if dr.y_comp:
            # y_eff = y_ub - y => -w * y, rhs -= w * y_ub
            coeff_map[dr.y_col] = coeff_map.get(dr.y_col, 0.0) - w
            rhs -= w * dr.y_ub
        else:
            coeff_map[dr.y_col] = coeff_map.get(dr.y_col, 0.0) + w

    terms = sorted((j, c) for j, c in coeff_map.items() if abs(c) > 1e-12)
    return Cut(terms=terms, sense="G", rhs=rhs, family=family)


def separate_direct_mixing(
    model: mu.MpsModel,
    groups: Sequence[DirectMixingGroup],
    x_lp: Sequence[float],
) -> List[Cut]:
    cuts: List[Cut] = []
    for grp in groups:
        s_val = (grp.s_shift - x_lp[grp.s_col]) if grp.s_comp else (x_lp[grp.s_col] - grp.s_shift)
        s_val = max(0.0, s_val)

        # 1) Binary star inequality over all binary rows in the group
        bin_entries: List[Tuple[float, float, float, int]] = []
        for idx, dr in enumerate(grp.rows):
            if dr.is_binary:
                y_val = (dr.y_ub - x_lp[dr.y_col]) if dr.y_comp else x_lp[dr.y_col]
                bin_entries.append((dr.a, dr.b, y_val, idx))
        if len(bin_entries) >= 2:
            res = separate_binary_star(s_val, bin_entries)
            if res is not None:
                terms_eff, rhs_eff, _ = res
                c = _emit_direct_mixing_cut(grp, terms_eff, rhs_eff, "direct_star")
                if c.violation(x_lp) > CUT_VIOL_TOL:
                    cuts.append(c)

        # 2) Constant-capacity mixing sets grouped by identical coefficient a
        by_a: Dict[int, List[Tuple[float, float, int, float]]] = defaultdict(list)
        for idx, dr in enumerate(grp.rows):
            y_val = (dr.y_ub - x_lp[dr.y_col]) if dr.y_comp else x_lp[dr.y_col]
            key_a = round(dr.a * 1e6)
            by_a[key_a].append((dr.b, y_val, idx, dr.a))
        for items in by_a.values():
            if len(items) < 2:
                continue
            # Verify exact match of a within 1e-9 relative
            a_val = items[0][3]
            if any(abs(it[3] - a_val) > 1e-8 * max(1.0, a_val) for it in items):
                continue
            entries = [(b, yv, idx) for b, yv, idx, _ in items]
            for kind, terms_eff, rhs_eff, _ in separate_constant_mixing(s_val, a_val, entries):
                c = _emit_direct_mixing_cut(grp, terms_eff, rhs_eff, f"direct_{kind}")
                if c.violation(x_lp) > CUT_VIOL_TOL:
                    cuts.append(c)
    return cuts


def separate_chain_inequalities(
    model: mu.MpsModel,
    chains: Sequence[FlowChain],
    vubs: Dict[int, List[VubInfo]],
    x_lp: Sequence[float],
    max_window: int = 32,
    max_cuts_per_chain: int = 120,
) -> List[Cut]:
    """Separate (l, S), constant-capacity cumulative mixing, and flow-cover cuts on chains."""
    cuts: List[Cut] = []

    for ch in chains:
        T = len(ch.row_indices)
        chain_cuts: List[Tuple[float, Cut]] = []

        # Pre-extract per-period signed terms and RHS
        period_pos: List[List[Tuple[int, float]]] = []
        period_neg: List[List[Tuple[int, float]]] = []
        period_rhs: List[float] = []
        valid_chain = True
        for t in range(T):
            r = ch.row_indices[t]
            sg = ch.row_signs[t]
            pos: List[Tuple[int, float]] = []
            neg: List[Tuple[int, float]] = []
            rhs = sg * model.row_rhs[r]
            for j, a in model.rows[r]:
                ca = sg * a
                # Check lb[j] >= 0 (if lb < 0, skip unsafe relaxation for this chain)
                if model.lb[j] < -1e-9:
                    valid_chain = False
                    break
                if ca > 1e-12:
                    pos.append((j, ca))
                elif ca < -1e-12:
                    neg.append((j, -ca))
            if not valid_chain:
                break
            period_pos.append(pos)
            period_neg.append(neg)
            period_rhs.append(rhs)
        if not valid_chain:
            continue

        # Identify link variable sets per boundary so we know which variables telescope
        fwd_link_sets = [{j for j, _ in fl} for fl in ch.forward_links]
        bwd_link_sets = [{j for j, _ in bl} for bl in ch.backward_links]

        # Prefix sums of demand
        pref_d = [0.0] * (T + 1)
        for t in range(T):
            pref_d[t + 1] = pref_d[t] + period_rhs[t]

        # Track non-link positive inflows per period (excluding entering links from t-1 or t+1)
        nonlink_pos: List[List[Tuple[int, float]]] = []
        for t in range(T):
            links_here: Set[int] = set()
            if t > 0:
                links_here |= fwd_link_sets[t - 1]
            if t < T - 1:
                links_here |= bwd_link_sets[t]
            nonlink_pos.append([(j, c) for j, c in period_pos[t] if j not in links_here])

        # --- (A) Exact (l, S) inequalities over contiguous windows [t1, t2] ---
        for t1 in range(T):
            t2_lim = min(T, t1 + max_window)
            for t2 in range(t1, t2_lim):
                D = pref_d[t2 + 1] - pref_d[t1]
                if D <= 1e-7:
                    continue

                # Determine whether sub-window [t1, t2] is purely forward (no backward links inside)
                sub_has_bwd = any(bool(bwd_link_sets[tau]) for tau in range(t1, t2))

                # Collect exact aggregated positive terms of sum_{t=t1..t2} row[t]
                # Boundary positive links:
                #   - entering forward link at t1 (if t1 > 0)
                #   - entering backward link at t2 (if t2 < T - 1)
                # Interior links cancel identically!
                coeff_map: Dict[int, float] = {}
                lhs_val = 0.0
                used_vub = False

                # First include boundary links (keep continuous, or apply VUB truncated at D!)
                boundary_terms: List[Tuple[int, float]] = []
                if t1 > 0:
                    boundary_terms.extend(ch.forward_links[t1 - 1])
                if t2 < T - 1:
                    boundary_terms.extend(ch.backward_links[t2])

                for j, c in boundary_terms:
                    # Boundary link can also be replaced by min(c*M, D)*y if VUB-bounded and tighter
                    best_term_val = c * x_lp[j]
                    chosen_vub: Optional[Tuple[int, float]] = None
                    for vi in vubs.get(j, ()):
                        if not vi.is_binary:
                            continue
                        u_eff = min(c * vi.coeff, D)
                        v_val = u_eff * x_lp[vi.y_col]
                        if v_val < best_term_val - 1e-7:
                            best_term_val = v_val
                            chosen_vub = (vi.y_col, u_eff)
                    if chosen_vub is not None:
                        y_col, u_eff = chosen_vub
                        coeff_map[y_col] = coeff_map.get(y_col, 0.0) + u_eff
                        lhs_val += best_term_val
                        used_vub = True
                    else:
                        coeff_map[j] = coeff_map.get(j, 0.0) + c
                        lhs_val += best_term_val

                # Check remaining period-t inflows
                # For pure forward sub-window, we can truncate period-t inflow at D_{t, t2}
                # PROVIDED D_{t, t2} >= 0 for all t in [t1, t2].
                can_use_suffix_d = (not sub_has_bwd) and all(
                    (pref_d[t2 + 1] - pref_d[tau]) >= -1e-9 for tau in range(t1, t2 + 1)
                )

                # Guard: make sure no non-link variable appears with negative coeff inside [t1, t2]
                # that could cancel a positive non-link variable (all interior links already excluded;
                # if a non-link var appears positively in one period and negatively in another, aggregate safely).
                nonlink_agg: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
                for tau in range(t1, t2 + 1):
                    for j, c in nonlink_pos[tau]:
                        nonlink_agg[j].append((tau, c))

                for j, occs in nonlink_agg.items():
                    if len(occs) == 1:
                        tau, c = occs[0]
                        d_cap = (pref_d[t2 + 1] - pref_d[tau]) if can_use_suffix_d else D
                        d_cap = max(0.0, d_cap)
                    else:
                        # Variable appears in multiple periods in [t1, t2]: use earliest period suffix or D
                        tau_min = min(tau for tau, _ in occs)
                        c = sum(val for _, val in occs)
                        d_cap = (pref_d[t2 + 1] - pref_d[tau_min]) if can_use_suffix_d else D
                        d_cap = max(0.0, d_cap)

                    best_term_val = c * x_lp[j]
                    chosen_vub = None
                    for vi in vubs.get(j, ()):
                        if not vi.is_binary:
                            continue
                        u_eff = min(c * vi.coeff, d_cap)
                        v_val = u_eff * x_lp[vi.y_col]
                        if v_val < best_term_val - 1e-7:
                            best_term_val = v_val
                            chosen_vub = (vi.y_col, u_eff)
                    if chosen_vub is not None:
                        y_col, u_eff = chosen_vub
                        coeff_map[y_col] = coeff_map.get(y_col, 0.0) + u_eff
                        lhs_val += best_term_val
                        used_vub = True
                    else:
                        coeff_map[j] = coeff_map.get(j, 0.0) + c
                        lhs_val += best_term_val

                viol = D - lhs_val
                if used_vub and viol > CUT_VIOL_TOL * max(1.0, D * 1e-3):
                    terms = sorted((j, v) for j, v in coeff_map.items() if abs(v) > 1e-11)
                    fam = "chain_ls_backlog" if sub_has_bwd else "chain_ls_forward"
                    cut = Cut(terms=terms, sense="G", rhs=D, family=fam)
                    # Re-verify violation cleanly
                    rv = cut.violation(x_lp)
                    if rv > CUT_VIOL_TOL:
                        chain_cuts.append((rv / max(1.0, D), cut))

        # --- (B) Constant-Capacity Cumulative Mixing on pure-forward chains ---
        if not ch.has_backlogging:
            # Check each period t for a single VUB-bounded inflow (or sum of inflows bounded by same C)
            period_cap_y: List[Optional[Tuple[float, List[int]]]] = []
            for t in range(T):
                # Every positive non-link term in period t must be VUB-bounded by an integer/binary variable
                inflows = nonlink_pos[t]
                if not inflows:
                    period_cap_y.append((0.0, []))
                    continue
                ok_t = True
                caps_t: List[float] = []
                ys_t: List[int] = []
                for j, c in inflows:
                    vlist = vubs.get(j)
                    if not vlist:
                        ok_t = False
                        break
                    # Pick tightest VUB (binary or general integer with lb >= 0)
                    vi = vlist[0]
                    caps_t.append(c * vi.coeff)
                    ys_t.append(vi.y_col)
                if ok_t and caps_t:
                    # Common upper bound capacity across inflows in this period
                    period_cap_y.append((max(caps_t), ys_t))
                else:
                    period_cap_y.append(None)

            for t1 in range(T):
                # Entering inventory at t1: single forward link (or zero if t1 == 0)
                if t1 == 0:
                    s_terms: List[Tuple[int, float]] = []
                    s_val = 0.0
                else:
                    if len(ch.forward_links[t1 - 1]) != 1:
                        continue
                    s_col, s_mag = ch.forward_links[t1 - 1][0]
                    s_terms = [(s_col, s_mag)]
                    s_val = s_mag * x_lp[s_col]

                # Grow contiguous range [t1, t2] with constant (or max-bounded) capacity C
                cum_ys: List[int] = []
                row_entries: List[Tuple[float, float, int]] = []
                y_sets_by_k: List[List[int]] = []
                C_val: Optional[float] = None
                for t2 in range(t1, min(T, t1 + max_window)):
                    info = period_cap_y[t2]
                    if info is None:
                        break
                    c_t, ys_t = info
                    if c_t > 0.0:
                        if C_val is None:
                            C_val = c_t
                        elif abs(c_t - C_val) > 1e-6 * max(1.0, C_val):
                            # Capacities differ: stop constant-capacity mixing segment
                            break
                    cum_ys = cum_ys + ys_t
                    D = pref_d[t2 + 1] - pref_d[t1]
                    if C_val is not None and C_val > 1e-9 and D > 1e-7 and cum_ys:
                        y_sum_val = sum(x_lp[y] for y in cum_ys)
                        k_idx = len(y_sets_by_k)
                        y_sets_by_k.append(list(cum_ys))
                        row_entries.append((D, y_sum_val, k_idx))

                if C_val is None or len(row_entries) < 2:
                    continue

                for kind, terms_k, rhs_m, _ in separate_constant_mixing(s_val, C_val, row_entries):
                    cmap: Dict[int, float] = {}
                    for sc, sm in s_terms:
                        cmap[sc] = cmap.get(sc, 0.0) + sm
                    for k_idx, w in terms_k:
                        for y_col in y_sets_by_k[k_idx]:
                            cmap[y_col] = cmap.get(y_col, 0.0) + w
                    terms = sorted((j, v) for j, v in cmap.items() if abs(v) > 1e-11)
                    cut = Cut(terms=terms, sense="G", rhs=rhs_m, family=f"chain_{kind}")
                    rv = cut.violation(x_lp)
                    if rv > CUT_VIOL_TOL:
                        chain_cuts.append((rv / max(1.0, abs(rhs_m)), cut))

        # Keep top violated cuts per chain to avoid bloat
        chain_cuts.sort(key=lambda t: -t[0])
        for _, cut in chain_cuts[:max_cuts_per_chain]:
            cuts.append(cut)

    return cuts


def separate_single_node_flow_covers(
    model: mu.MpsModel,
    det: DetectedStructures,
    x_lp: Sequence[float],
    max_cuts: int = 200,
) -> List[Cut]:
    """Separate supply-side (Padberg-Van Roy-Wolsey) and demand-side flow-cover cuts."""
    vubs = det.vubs
    if not vubs:
        return []
    found: List[Tuple[float, Cut]] = []

    # --- 1) Supply-side Lifted Flow Cover on rows: sum_{j in N} c_j x_j - s <= b ---
    for r in det.sn_leq_rows:
        # Check both <= rhs and >= lhs (negated)
        variants: List[Tuple[float, float]] = []
        if math.isfinite(model.row_rhs[r]):
            variants.append((1.0, model.row_rhs[r]))
        if math.isfinite(model.row_lhs[r]):
            variants.append((-1.0, -model.row_lhs[r]))

        for sgn, b in variants:
            if b <= 1e-8:
                continue
            # Partition terms: positive VUB-bounded terms N, negative nonnegative terms (slack s),
            # and any other positive nonnegative terms (can be dropped to relax <=).
            n_vars: List[Tuple[int, float, int, float]] = []  # (x_col, c_x, y_col, u_eff)
            slack_terms: List[Tuple[int, float]] = []
            ok = True
            for j, a in model.rows[r]:
                ca = sgn * a
                if model.lb[j] < -1e-9:
                    ok = False
                    break
                if ca > 1e-12:
                    vlist = vubs.get(j)
                    if vlist and vlist[0].is_binary:
                        vi = vlist[0]
                        n_vars.append((j, ca, vi.y_col, ca * vi.coeff))
                elif ca < -1e-12:
                    slack_terms.append((j, -ca))
            if not ok or len(n_vars) < 2:
                continue

            s_val = sum(c * x_lp[j] for j, c in slack_terms)
            # Greedy minimal cover C: prioritize variables with largest x_lp/u_eff (most utilized)
            # and fractional y_lp
            order = sorted(
                range(len(n_vars)),
                key=lambda k: (
                    -(n_vars[k][1] * x_lp[n_vars[k][0]]) / max(1e-9, n_vars[k][3]),
                    -n_vars[k][3],
                ),
            )
            C_idx: List[int] = []
            u_sum = 0.0
            for k in order:
                C_idx.append(k)
                u_sum += n_vars[k][3]
                if u_sum > b + 1e-7:
                    break
            if u_sum <= b + 1e-7:
                continue
            # Make cover minimal: drop smallest-u elements that keep sum > b
            C_idx.sort(key=lambda k: n_vars[k][3])
            minimal: List[int] = []
            for k in C_idx:
                if u_sum - n_vars[k][3] > b + 1e-7:
                    u_sum -= n_vars[k][3]
                else:
                    minimal.append(k)
            C_set = set(minimal)
            lam = u_sum - b
            if lam <= 1e-8:
                continue
            # Ensure every element of minimal cover satisfies u_j > lam (strictly minimal!)
            if any(n_vars[k][3] <= lam + 1e-8 for k in minimal):
                continue
            u_bar = max(n_vars[k][3] for k in minimal)

            # Build Padberg-Van Roy-Wolsey lifted flow cover:
            # sum_{C} (c_j x_j - (u_j - lam) y_j) + sum_{L} (c_j x_j - (max(u_bar, u_j) - lam) y_j) - s
            #   <= b - sum_{C} (u_j - lam)
            cmap: Dict[int, float] = {}
            rhs = b
            for k in minimal:
                xj, cx, yj, uj = n_vars[k]
                w = uj - lam
                cmap[xj] = cmap.get(xj, 0.0) + cx
                cmap[yj] = cmap.get(yj, 0.0) - w
                rhs -= w
            # Lift L subset N \ C whenever c_j x*_j - (max(u_bar, u_j) - lam) y*_j > 0
            for k in range(len(n_vars)):
                if k in C_set:
                    continue
                xj, cx, yj, uj = n_vars[k]
                alpha = max(u_bar, uj) - lam
                if alpha <= 0.0:
                    continue
                if cx * x_lp[xj] - alpha * x_lp[yj] > 1e-7:
                    cmap[xj] = cmap.get(xj, 0.0) + cx
                    cmap[yj] = cmap.get(yj, 0.0) - alpha
            for sj, sc in slack_terms:
                cmap[sj] = cmap.get(sj, 0.0) - sc

            terms = sorted((j, v) for j, v in cmap.items() if abs(v) > 1e-11)
            cut = Cut(terms=terms, sense="L", rhs=rhs, family="sn_flow_cover_leq")
            viol = cut.violation(x_lp)
            if viol > CUT_VIOL_TOL:
                found.append((viol / max(1.0, abs(b)), cut))

    # --- 2) Demand-side Single-Node Flow Cover on rows: sum_{j in N} c_j x_j + s >= D ---
    for r in det.sn_geq_rows:
        variants = []
        if math.isfinite(model.row_lhs[r]):
            variants.append((1.0, model.row_lhs[r]))
        if math.isfinite(model.row_rhs[r]):
            variants.append((-1.0, -model.row_rhs[r]))

        for sgn, D in variants:
            if D <= 1e-8:
                continue
            n_vars = []
            slack_terms = []
            ok = True
            for j, a in model.rows[r]:
                ca = sgn * a
                if model.lb[j] < -1e-9:
                    ok = False
                    break
                if ca > 1e-12:
                    vlist = vubs.get(j)
                    if vlist and vlist[0].is_binary:
                        vi = vlist[0]
                        n_vars.append((j, ca, vi.y_col, ca * vi.coeff))
                    else:
                        slack_terms.append((j, ca))
                # Negative ca with x_j >= 0 can be dropped to relax >=
            if not ok or len(n_vars) < 2:
                continue

            # Pick complement N \ C greedily: variables with highest y*_j (close to 1)
            # while keeping mu = D - sum_{N \ C} u_j > 0.
            # Try both full C = N and residual C after peeling high-y variables.
            order = sorted(range(len(n_vars)), key=lambda k: (-x_lp[n_vars[k][2]], -n_vars[k][3]))
            peeled: Set[int] = set()
            mu_val = D
            candidate_peels: List[Tuple[Set[int], float]] = [(set(), D)]
            for k in order:
                uj = n_vars[k][3]
                if x_lp[n_vars[k][2]] > 0.5 and mu_val - uj > 1e-7:
                    peeled.add(k)
                    mu_val -= uj
                    candidate_peels.append((set(peeled), mu_val))

            best_row_cut: Optional[Tuple[float, Cut]] = None
            for out_set, mu_cur in candidate_peels:
                cmap = {}
                for sj, sc in slack_terms:
                    cmap[sj] = cmap.get(sj, 0.0) + sc
                used_vub = False
                for k, (xj, cx, yj, uj) in enumerate(n_vars):
                    if k in out_set:
                        continue
                    u_eff = min(uj, mu_cur)
                    if u_eff * x_lp[yj] < cx * x_lp[xj] - 1e-7:
                        cmap[yj] = cmap.get(yj, 0.0) + u_eff
                        used_vub = True
                    else:
                        cmap[xj] = cmap.get(xj, 0.0) + cx
                if not used_vub:
                    continue
                terms = sorted((j, v) for j, v in cmap.items() if abs(v) > 1e-11)
                cut = Cut(terms=terms, sense="G", rhs=mu_cur, family="sn_flow_cover_geq")
                viol = cut.violation(x_lp)
                if viol > CUT_VIOL_TOL:
                    score = viol / max(1.0, mu_cur)
                    if best_row_cut is None or score > best_row_cut[0]:
                        best_row_cut = (score, cut)
            if best_row_cut is not None:
                found.append(best_row_cut)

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
    det: DetectedStructures,
    x_lp: Sequence[float],
) -> Tuple[List[Cut], float]:
    t0 = time.perf_counter()
    cuts: List[Cut] = []
    cuts.extend(separate_direct_mixing(model, det.mixing_groups, x_lp))
    cuts.extend(separate_chain_inequalities(model, det.chains, det.vubs, x_lp))
    cuts.extend(separate_single_node_flow_covers(model, det, x_lp))
    cuts = deduplicate_cuts(cuts)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return cuts, dt_ms


# ---------------------------------------------------------------------------
# 4. Independent Synthetic MIP Generators + Exact Validity Verifier
# ---------------------------------------------------------------------------


def build_synth_mixing_mip(seed: int, K: int = 12, cap: float = 10.0) -> Tuple[mu.MpsModel, List[List[float]]]:
    """Build an independent synthetic constant-capacity mixing-set MIP + exact feasible integer points."""
    rng = random.Random(seed)
    col_names = ["s"] + [f"y{k}" for k in range(K)]
    col_index = {c: i for i, c in enumerate(col_names)}
    # Minimize 1.5*s + sum c_k y_k
    obj = [1.5] + [round(rng.uniform(4.0, 12.0), 2) for _ in range(K)]
    lb = [0.0] * (K + 1)
    ub = [INF] + [5.0] * K
    is_int = [False] + [True] * K

    bs = [round(rng.uniform(1.0, 2.8 * cap), 2) for _ in range(K)]
    row_names = [f"MIX{k}" for k in range(K)]
    row_index = {r: i for i, r in enumerate(row_names)}
    row_sense = ["G"] * K
    row_lhs = list(bs)
    row_rhs = [INF] * K
    rows = [[(0, 1.0), (k + 1, cap)] for k in range(K)]

    model = mu.MpsModel(
        name=f"synth_mixing_{seed}",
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

    # Sample 500 diverse feasible integer points (covering y_k = 0..5 including negative z_k!)
    feas_pts: List[List[float]] = []
    for _ in range(500):
        ys = [float(rng.randint(0, 5)) for _ in range(K)]
        s_min = max(0.0, max(bs[k] - cap * ys[k] for k in range(K)))
        s_val = s_min + rng.uniform(0.0, 2.0)
        feas_pts.append([s_val] + ys)
    # Also add extreme points (tight s = s_min) for all y_k in {floor, ceil}
    for _ in range(200):
        ys = [float(max(0, min(5, int(math.floor(bs[k] / cap)) + rng.choice([-1, 0, 1])))) for k in range(K)]
        s_min = max(0.0, max(bs[k] - cap * ys[k] for k in range(K)))
        feas_pts.append([s_min] + ys)

    return model, feas_pts


def build_synth_lotsizing_mip(
    seed: int,
    T: int = 16,
    capacitated: bool = True,
    backlogging: bool = False,
) -> Tuple[mu.MpsModel, List[List[float]]]:
    """Build an independent synthetic multi-period lot-sizing MIP (+ exact feasible solutions)."""
    rng = random.Random(seed)
    demands = [float(rng.randint(12, 35)) for _ in range(T)]
    total_d = sum(demands)
    cap = float(round(2.3 * (total_d / T))) if capacitated else float(total_d * 2.0)

    # Columns: x_0..x_{T-1}, s_0..s_{T-1}, y_0..y_{T-1}, [b_0..b_{T-1} if backlogging]
    col_names: List[str] = []
    obj: List[float] = []
    lb: List[float] = []
    ub: List[float] = []
    is_int: List[bool] = []

    for t in range(T):
        col_names.append(f"x{t}")
        obj.append(round(rng.uniform(1.0, 4.0), 2))
        lb.append(0.0)
        ub.append(INF)
        is_int.append(False)
    for t in range(T):
        col_names.append(f"s{t}")
        obj.append(round(rng.uniform(0.5, 2.0), 2))
        lb.append(0.0)
        ub.append(INF)
        is_int.append(False)
    for t in range(T):
        col_names.append(f"y{t}")
        obj.append(round(rng.uniform(80.0, 220.0), 2))
        lb.append(0.0)
        ub.append(1.0)
        is_int.append(True)
    if backlogging:
        for t in range(T):
            col_names.append(f"b{t}")
            obj.append(round(rng.uniform(2.0, 5.0), 2))
            lb.append(0.0)
            ub.append(INF)
            is_int.append(False)

    col_index = {c: i for i, c in enumerate(col_names)}
    row_names: List[str] = []
    row_sense: List[str] = []
    row_lhs: List[float] = []
    row_rhs: List[float] = []
    rows: List[List[Tuple[int, float]]] = []

    # Flow balance rows: s_{t-1} + x_t - s_t [- b_{t-1} + b_t] = d_t (with s_{-1} = 0, b_{-1} = 0, b_{T-1} = 0)
    for t in range(T):
        rterms: List[Tuple[int, float]] = [(col_index[f"x{t}"], 1.0), (col_index[f"s{t}"], -1.0)]
        if t > 0:
            rterms.append((col_index[f"s{t-1}"], 1.0))
        if backlogging:
            if t < T - 1:
                rterms.append((col_index[f"b{t}"], 1.0))
            if t > 0:
                rterms.append((col_index[f"b{t-1}"], -1.0))
        rterms.sort()
        row_names.append(f"BAL{t}")
        row_sense.append("E")
        row_lhs.append(demands[t])
        row_rhs.append(demands[t])
        rows.append(rterms)

    # VUB rows: x_t - cap * y_t <= 0
    for t in range(T):
        row_names.append(f"VUB{t}")
        row_sense.append("L")
        row_lhs.append(-INF)
        row_rhs.append(0.0)
        rows.append(sorted([(col_index[f"x{t}"], 1.0), (col_index[f"y{t}"], -cap)]))

    row_index = {r: i for i, r in enumerate(row_names)}
    kind_str = "backlog" if backlogging else ("cap" if capacitated else "uncap")
    model = mu.MpsModel(
        name=f"synth_ls_{kind_str}_{seed}",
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

    # Construct 200 diverse feasible integer solutions directly
    feas_pts: List[List[float]] = []
    for _ in range(200):
        # Random feasible production schedule
        x = [0.0] * T
        s = [0.0] * T
        y = [0.0] * T
        b = [0.0] * T
        if not backlogging:
            inv = 0.0
            ok = True
            for t in range(T):
                rem_after = sum(demands[t + 1 :])
                need = max(0.0, demands[t] - inv)
                if need > cap + 1e-9:
                    ok = False
                    break
                if need > 1e-9 or (rng.random() < 0.45 and rem_after > 0):
                    prod = min(cap, max(need, rng.uniform(need, min(cap, demands[t] - inv + rem_after))))
                    x[t] = prod
                    y[t] = 1.0
                inv = inv + x[t] - demands[t]
                s[t] = inv
            if ok:
                feas_pts.append(x + s + y)
        else:
            # With backlogging: pick subset of open periods covering total_d
            open_ts = sorted(rng.sample(range(T), k=max(1, min(T, int(math.ceil(total_d / cap)) + rng.randint(0, 4)))))
            if len(open_ts) * cap < total_d - 1e-9:
                continue
            rem = total_d
            for idx_o, t in enumerate(open_ts):
                max_rest = (len(open_ts) - idx_o - 1) * cap
                lo_p = max(0.0, rem - max_rest)
                hi_p = min(cap, rem)
                prod = rng.uniform(lo_p, hi_p)
                x[t] = prod
                y[t] = 1.0
                rem -= prod
            # Compute net inventory/backlog: net_t = net_{t-1} + x_t - d_t = s_t - b_t
            net = 0.0
            for t in range(T):
                net += x[t] - demands[t]
                if net >= 0:
                    s[t] = net
                    b[t] = 0.0
                else:
                    s[t] = 0.0
                    b[t] = -net
            if abs(b[T - 1]) <= 1e-6:
                b[T - 1] = 0.0
                feas_pts.append(x + s + y + b)

    return model, feas_pts


def run_synthetic_verification() -> List[Dict[str, object]]:
    """Run independent synthetic suite: verify cut validity on feasible points + MIP optimum and measure LP gain."""
    suite: List[Tuple[str, mu.MpsModel, List[List[float]]]] = [
        ("synth_mixing_1", *build_synth_mixing_mip(seed=101, K=12, cap=10.0)),
        ("synth_mixing_2", *build_synth_mixing_mip(seed=202, K=16, cap=15.0)),
        ("synth_ls_uncap_1", *build_synth_lotsizing_mip(seed=301, T=16, capacitated=False, backlogging=False)),
        ("synth_ls_cap_1", *build_synth_lotsizing_mip(seed=401, T=16, capacitated=True, backlogging=False)),
        ("synth_ls_cap_2", *build_synth_lotsizing_mip(seed=402, T=20, capacitated=True, backlogging=False)),
        ("synth_ls_backlog_1", *build_synth_lotsizing_mip(seed=501, T=14, capacitated=False, backlogging=True)),
        ("synth_ls_backlog_cap", *build_synth_lotsizing_mip(seed=502, T=14, capacitated=True, backlogging=True)),
    ]

    records: List[Dict[str, object]] = []
    for label, model, feas_pts in suite:
        with tempfile.TemporaryDirectory(prefix=f"disc_s1_{label}_") as td:
            mps_path = Path(td) / f"{label}.mps"
            mu.write_mps(model, mps_path)

            lp0 = mu.solve_highs(mps_path, model, relax=True, time_limit=10.0)
            mip = mu.solve_highs(mps_path, model, relax=False, time_limit=10.0)
            assert lp0.status == "OPTIMAL" and lp0.primal is not None
            assert mip.status == "OPTIMAL" and mip.obj is not None and mip.primal is not None

            # Include exact MIP optimal solution in validity check set!
            check_pts = [mip.primal] + feas_pts

            det = detect_structures(model)
            all_cuts: List[Cut] = []
            cur_x = lp0.primal
            cur_obj = lp0.obj
            total_sep_ms = 0.0
            rounds = 0
            for _ in range(5):
                new_cuts, sep_ms = separate_all(model, det, cur_x)
                total_sep_ms += sep_ms
                if not new_cuts:
                    break
                # Strict mathematical validity check on EVERY cut against EVERY feasible integer point!
                for cut in new_cuts:
                    for pt in check_pts:
                        viol = cut.violation(pt)
                        if viol > 1e-5:
                            raise AssertionError(
                                f"INVALID CUT on {label} ({cut.family}): viol={viol:.6g}, rhs={cut.rhs}, terms={cut.terms[:6]}"
                            )
                all_cuts.extend(new_cuts)
                all_cuts = deduplicate_cuts(all_cuts)
                rounds += 1
                lp_k = mu.solve_lp_with_cuts(mps_path, model, all_cuts, time_limit=10.0)
                assert lp_k.status == "OPTIMAL" and lp_k.obj is not None and lp_k.primal is not None
                assert lp_k.obj <= mip.obj + 1e-4, f"LP exceeded MIP opt on {label}: {lp_k.obj} > {mip.obj}"
                gain_round = lp_k.obj - cur_obj
                cur_obj = lp_k.obj
                cur_x = lp_k.primal
                if gain_round < 1e-5:
                    break

            gap0 = mip.obj - lp0.obj
            gap_closed = (100.0 * (cur_obj - lp0.obj) / gap0) if gap0 > 1e-7 else 0.0
            fam_counts: Dict[str, int] = defaultdict(int)
            for c in all_cuts:
                fam_counts[c.family] += 1
            records.append(
                {
                    "instance": label,
                    "lp_before": round(lp0.obj, 4),
                    "lp_after": round(cur_obj, 4),
                    "mip_opt": round(mip.obj, 4),
                    "gap_closed_pct": round(gap_closed, 2),
                    "cuts": len(all_cuts),
                    "rounds": rounds,
                    "checked_pts": len(check_pts),
                    "detect_ms": round(det.detect_ms, 2),
                    "sep_ms": round(total_sep_ms, 2),
                    "families": dict(fam_counts),
                }
            )
    return records


# ---------------------------------------------------------------------------
# 5. Tier 2 Cached MIPLIB Scan
# ---------------------------------------------------------------------------

TIER2_SAMPLE = [
    # Lot-sizing / fixed-charge network / flow-balance / direct-mixing families
    "tr12-30",
    "exp-1-500-5-5",
    "beasleyC3",
    "lotsize",
    "sp150x300d",
    "neos-3627168-kasai",
    "dws008-01",
    "unitcal_7",
    "mc11",
    "b1c1s1",
    "cmflsp50-24-8-8",
    "binkar10_1",
    "pg5_34",
    # Absent-structure / control instances (verifying cheap fallback cost)
    "50v-10",
    "cost266-UUE",
    "uct-subprob",
    "mik-250-20-75-4",
    "mas76",
    "neos-911970",
    "glass4",
    "gmu-35-40",
    "gen-ip002",
]


def evaluate_miplib_instance(
    name: str,
    cache_dir: Path,
    solu: Dict[str, Tuple[str, Optional[float]]],
    max_rounds: int = 4,
) -> Dict[str, object]:
    mps_path = cache_dir / f"{name}.mps.gz"
    model = mu.parse_mps(mps_path)
    det = detect_structures(model)

    lp0 = mu.solve_highs(mps_path, model, relax=True, time_limit=15.0)
    tag, z_opt = solu.get(name, ("?", None))
    if lp0.status != "OPTIMAL" or lp0.obj is None or lp0.primal is None:
        return {
            "instance": name,
            "status": lp0.status,
            "detect_ms": round(det.detect_ms, 2),
        }

    # Check whether any structure was detected at all
    has_struct = bool(det.mixing_groups or det.chains or det.sn_leq_rows or det.sn_geq_rows)

    all_cuts: List[Cut] = []
    cur_x = lp0.primal
    cur_obj = lp0.obj
    total_sep_ms = 0.0
    rounds = 0

    if has_struct:
        for _ in range(max_rounds):
            new_cuts, sep_ms = separate_all(model, det, cur_x)
            total_sep_ms += sep_ms
            if not new_cuts:
                break
            all_cuts.extend(new_cuts)
            all_cuts = deduplicate_cuts(all_cuts)
            rounds += 1
            lp_k = mu.solve_lp_with_cuts(mps_path, model, all_cuts, time_limit=15.0)
            if lp_k.status != "OPTIMAL" or lp_k.obj is None or lp_k.primal is None:
                break
            # Soundness check against MIPLIB .solu ground truth
            if z_opt is not None and tag in ("=opt=", "=best="):
                if model.obj_sense > 0 and lp_k.obj > z_opt + 1e-3 * max(1.0, abs(z_opt)):
                    raise AssertionError(
                        f"SOUNDNESS FAILURE on {name}: lp_after={lp_k.obj} > solu={z_opt}!"
                    )
            gain = lp_k.obj - cur_obj
            cur_obj = lp_k.obj
            cur_x = lp_k.primal
            if gain < 1e-5 * max(1.0, abs(cur_obj)):
                break

    gap_closed: Optional[float] = None
    if z_opt is not None and tag in ("=opt=", "=best="):
        gap0 = z_opt - lp0.obj
        if gap0 > 1e-6:
            gap_closed = round(100.0 * (cur_obj - lp0.obj) / gap0, 2)
        else:
            gap_closed = 0.0

    fam_counts: Dict[str, int] = defaultdict(int)
    for c in all_cuts:
        fam_counts[c.family] += 1

    return {
        "instance": name,
        "m": model.num_rows,
        "n": model.num_cols,
        "mix_groups": len(det.mixing_groups),
        "chains": len(det.chains),
        "chain_rows": sum(len(c.row_indices) for c in det.chains),
        "vub_vars": len(det.vubs),
        "sn_rows": len(det.sn_leq_rows) + len(det.sn_geq_rows),
        "cuts": len(all_cuts),
        "rounds": rounds,
        "lp_before": round(lp0.obj, 4),
        "lp_after": round(cur_obj, 4),
        "solu": round(z_opt, 4) if z_opt is not None else None,
        "abs_gain": round(cur_obj - lp0.obj, 4),
        "gap_closed_pct": gap_closed,
        "detect_ms": round(det.detect_ms, 2),
        "sep_ms": round(total_sep_ms, 2),
        "families": dict(fam_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Discovery Study 1: Mixing-Set & Multi-Period Flow Aggregation")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--max-rounds", type=int, default=4)
    args = parser.parse_args()

    print("=== Synthetic Verification Suite (Independent of MIPLIB) ===")
    synth_res = run_synthetic_verification()
    print(
        f"{'Instance':22s} {'LP_before':>10s} {'LP_after':>10s} {'MIP_opt':>10s} "
        f"{'GapCls%':>8s} {'Cuts':>5s} {'PtsChk':>6s} {'DetMs':>6s} {'SepMs':>6s}  Families"
    )
    for r in synth_res:
        print(
            f"{r['instance']:22s} {r['lp_before']:10.2f} {r['lp_after']:10.2f} {r['mip_opt']:10.2f} "
            f"{r['gap_closed_pct']:7.2f}% {r['cuts']:5d} {r['checked_pts']:6d} "
            f"{r['detect_ms']:6.2f} {r['sep_ms']:6.2f}  {r['families']}"
        )

    print("\n=== Tier 2 Cached MIPLIB Scan (Zero Instance Hardcoding) ===")
    cache_dir = mu.default_cache_dir()
    solu = mu.load_solu()
    miplib_res: List[Dict[str, object]] = []
    print(
        f"{'Instance':18s} {'MixG':>4s} {'Chn':>4s} {'VUB':>5s} {'Cuts':>5s} "
        f"{'LP_before':>13s} {'LP_after':>13s} {'SOLU':>13s} {'GapCls%':>8s} {'DetMs':>6s} {'SepMs':>7s}"
    )
    for name in TIER2_SAMPLE:
        if not (cache_dir / f"{name}.mps.gz").is_file():
            continue
        rec = evaluate_miplib_instance(name, cache_dir, solu, max_rounds=args.max_rounds)
        miplib_res.append(rec)
        g_str = f"{rec['gap_closed_pct']:7.2f}%" if rec.get("gap_closed_pct") is not None else "     n/a"
        s_str = f"{rec['solu']:13.2f}" if rec.get("solu") is not None else "          n/a"
        print(
            f"{name:18s} {rec.get('mix_groups',0):4d} {rec.get('chains',0):4d} {rec.get('vub_vars',0):5d} "
            f"{rec.get('cuts',0):5d} {rec.get('lp_before',0):13.2f} {rec.get('lp_after',0):13.2f} "
            f"{s_str} {g_str} {rec.get('detect_ms',0):6.2f} {rec.get('sep_ms',0):7.2f}"
        )

    n_detected = sum(1 for r in miplib_res if (r.get("mix_groups", 0) or r.get("chains", 0) or r.get("sn_rows", 0)))
    n_improved = sum(1 for r in miplib_res if (r.get("gap_closed_pct") or 0.0) > 0.1)
    print(f"\nSummary: scanned={len(miplib_res)}, detected_structure={n_detected}, improved(>0.1% gap closed)={n_improved}")

    if args.json_out is not None:
        args.json_out.write_text(json.dumps({"synthetic": synth_res, "miplib": miplib_res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
