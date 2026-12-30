//! Deterministic DSATUR greedy coloring, exact iterative `k`-colorability search, and obstruction shrinking.

use crate::budget::Budget;
use crate::search::separator_blocks::Block;
use std::cmp::Reverse;
use std::collections::BTreeSet;

/// Outcome of an exact bounded `k`-colorability check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KColorResult {
    Colorable(Vec<usize>),
    Uncolorable { visits: usize },
    BudgetExceeded,
}

/// Compact vertex-critical non-`k`-colorable induced subgraph of a block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObstructionSubgraph {
    pub orig_verts: Vec<usize>,
    pub local_edges: Vec<(usize, usize)>,
}

fn smallest_free_color(mask: u64, overflow: Option<&BTreeSet<usize>>) -> usize {
    if mask != u64::MAX {
        return mask.trailing_ones() as usize;
    }
    let mut c = 64usize;
    if let Some(set) = overflow {
        while set.contains(&c) {
            c += 1;
        }
    }
    c
}

/// Global deterministic DSATUR greedy coloring in `O((V + E) log V)` using `BTreeSet`.
#[must_use]
pub fn dsatur_greedy(adj: &[Vec<usize>], budget: Budget) -> Option<(usize, Vec<usize>)> {
    let n = adj.len();
    if n == 0 {
        return Some((0, Vec::new()));
    }
    let mut sat_deg = vec![0usize; n];
    let mut nbr_mask = vec![0u64; n];
    let mut nbr_overflow: Vec<Option<BTreeSet<usize>>> = vec![None; n];
    let mut color = vec![usize::MAX; n];
    let mut pq: BTreeSet<(usize, usize, Reverse<usize>)> = BTreeSet::new();

    for (v, nbrs) in adj.iter().enumerate() {
        pq.insert((0, nbrs.len(), Reverse(v)));
    }
    crate::work::add(n as u64);

    let mut max_c = 0usize;
    let mut colored = 0usize;
    while let Some((_, _, Reverse(v))) = pq.pop_last() {
        colored += 1;
        if colored.is_multiple_of(256) && budget.is_stopped() {
            return None;
        }
        let c = smallest_free_color(nbr_mask[v], nbr_overflow[v].as_ref());
        color[v] = c;
        if c > max_c {
            max_c = c;
        }
        let deg_v = adj[v].len();
        crate::work::add(deg_v.max(1) as u64);

        for &u in &adj[v] {
            if color[u] != usize::MAX {
                continue;
            }
            let added = if c < 64 {
                let bit = 1u64 << c;
                if (nbr_mask[u] & bit) == 0 {
                    nbr_mask[u] |= bit;
                    true
                } else {
                    false
                }
            } else {
                nbr_overflow[u].get_or_insert_with(BTreeSet::new).insert(c)
            };
            if added {
                let old_sat = sat_deg[u];
                let deg_u = adj[u].len();
                pq.remove(&(old_sat, deg_u, Reverse(u)));
                sat_deg[u] = old_sat + 1;
                pq.insert((old_sat + 1, deg_u, Reverse(u)));
            }
        }
    }
    Some((max_c + 1, color))
}

fn peel_k_core(adj: &[Vec<usize>], k: usize) -> (Vec<usize>, Vec<usize>, Vec<Vec<usize>>) {
    let n = adj.len();
    let mut deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut removed = vec![false; n];
    let mut peel_order = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    for (v, &d) in deg.iter().enumerate() {
        if d < k {
            removed[v] = true;
            queue.push_back(v);
        }
    }
    while let Some(v) = queue.pop_front() {
        peel_order.push(v);
        for &u in &adj[v] {
            if !removed[u] {
                deg[u] -= 1;
                if deg[u] < k {
                    removed[u] = true;
                    queue.push_back(u);
                }
            }
        }
    }
    let core_verts: Vec<usize> = (0..n).filter(|&v| !removed[v]).collect();
    let mut to_core = vec![usize::MAX; n];
    for (ci, &v) in core_verts.iter().enumerate() {
        to_core[v] = ci;
    }
    let mut core_adj = vec![Vec::new(); core_verts.len()];
    for (ci, &v) in core_verts.iter().enumerate() {
        for &u in &adj[v] {
            if to_core[u] != usize::MAX {
                core_adj[ci].push(to_core[u]);
            }
        }
    }
    (core_verts, peel_order, core_adj)
}

fn greedy_maximal_clique(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len();
    if n == 0 {
        return Vec::new();
    }
    let start = (0..n)
        .max_by_key(|&v| (adj[v].len(), Reverse(v)))
        .unwrap_or(0);
    let mut clique = vec![start];
    let mut cands: Vec<usize> = adj[start].clone();
    while !cands.is_empty() {
        let next = *cands
            .iter()
            .max_by_key(|&&v| (adj[v].len(), Reverse(v)))
            .unwrap_or(&cands[0]);
        clique.push(next);
        cands.retain(|&u| u != next && adj[next].binary_search(&u).is_ok());
    }
    clique
}

struct ExactFrame {
    v: usize,
    next_c: usize,
    c_limit: usize,
    prev_used: usize,
    assigned: Option<usize>,
}

struct ExactColorState<'a> {
    adj: &'a [Vec<usize>],
    k: usize,
    color: Vec<usize>,
    forb_cnt: Vec<u16>,
    sat_mask: Vec<u64>,
}

impl<'a> ExactColorState<'a> {
    fn new(adj: &'a [Vec<usize>], k: usize) -> Self {
        let n = adj.len();
        Self {
            adj,
            k,
            color: vec![usize::MAX; n],
            forb_cnt: vec![0u16; n * k],
            sat_mask: vec![0u64; n],
        }
    }

    fn assign_and_check(&mut self, v: usize, c: usize) -> bool {
        self.color[v] = c;
        let bit = 1u64 << c;
        let full = if self.k == 64 {
            u64::MAX
        } else {
            (1u64 << self.k) - 1
        };
        let mut ok = true;
        for &u in &self.adj[v] {
            let slot = u * self.k + c;
            if self.forb_cnt[slot] == 0 {
                self.sat_mask[u] |= bit;
                if self.color[u] == usize::MAX && self.sat_mask[u] == full {
                    ok = false;
                }
            }
            self.forb_cnt[slot] += 1;
        }
        ok
    }

    fn unassign(&mut self, v: usize, c: usize) {
        self.color[v] = usize::MAX;
        let bit = 1u64 << c;
        for &u in &self.adj[v] {
            let slot = u * self.k + c;
            self.forb_cnt[slot] -= 1;
            if self.forb_cnt[slot] == 0 {
                self.sat_mask[u] &= !bit;
            }
        }
    }

    fn pick_next_vertex(&self) -> Option<usize> {
        let mut best: Option<(u32, usize, Reverse<usize>, usize)> = None;
        for v in 0..self.adj.len() {
            if self.color[v] != usize::MAX {
                continue;
            }
            let sat = self.sat_mask[v].count_ones();
            let deg = self.adj[v].len();
            let cand = (sat, deg, Reverse(v), v);
            if best.is_none_or(|b| cand > b) {
                best = Some(cand);
            }
        }
        best.map(|(_, _, _, v)| v)
    }
}

fn solve_core_k_color(
    core_adj: &[Vec<usize>],
    k: usize,
    max_visits: usize,
    budget: Budget,
) -> KColorResult {
    let n = core_adj.len();
    if n == 0 {
        return KColorResult::Colorable(Vec::new());
    }
    let clique = greedy_maximal_clique(core_adj);
    if clique.len() > k {
        return KColorResult::Uncolorable { visits: 1 };
    }
    let mut st = ExactColorState::new(core_adj, k);
    for (c, &v) in clique.iter().enumerate() {
        if !st.assign_and_check(v, c) {
            return KColorResult::Uncolorable { visits: 1 };
        }
    }
    let Some(first_v) = st.pick_next_vertex() else {
        return KColorResult::Colorable(st.color);
    };
    let init_used = clique.len();
    let mut stack = vec![ExactFrame {
        v: first_v,
        next_c: 0,
        c_limit: (init_used + 1).min(k),
        prev_used: init_used,
        assigned: None,
    }];
    let mut visits = 0usize;

    while let Some(top) = stack.last_mut() {
        if let Some(prev_c) = top.assigned.take() {
            st.unassign(top.v, prev_c);
        }
        let mut advanced = false;
        while top.next_c < top.c_limit {
            let c = top.next_c;
            top.next_c += 1;
            if (st.sat_mask[top.v] & (1u64 << c)) != 0 {
                continue;
            }
            visits += 1;
            if visits.is_multiple_of(64) {
                crate::work::add(64);
                if budget.is_stopped() {
                    return KColorResult::BudgetExceeded;
                }
            }
            if visits > max_visits {
                return KColorResult::BudgetExceeded;
            }
            let ok = st.assign_and_check(top.v, c);
            if !ok {
                st.unassign(top.v, c);
                continue;
            }
            top.assigned = Some(c);
            let new_used = top.prev_used.max(c + 1);
            if let Some(next_v) = st.pick_next_vertex() {
                stack.push(ExactFrame {
                    v: next_v,
                    next_c: 0,
                    c_limit: (new_used + 1).min(k),
                    prev_used: new_used,
                    assigned: None,
                });
                advanced = true;
                break;
            }
            return KColorResult::Colorable(st.color);
        }
        if !advanced {
            stack.pop();
        }
    }
    crate::work::add((visits % 64) as u64);
    KColorResult::Uncolorable {
        visits: visits.max(1),
    }
}

/// Exact iterative DSATUR `k`-colorability check with `k`-core peeling and clique symmetry breaking.
#[must_use]
pub fn check_k_colorable(
    adj: &[Vec<usize>],
    k: usize,
    max_visits: usize,
    budget: Budget,
) -> KColorResult {
    let n = adj.len();
    if k == 0 {
        return if n == 0 {
            KColorResult::Colorable(Vec::new())
        } else {
            KColorResult::Uncolorable { visits: 1 }
        };
    }
    if k > 64 || n == 0 {
        return if n == 0 {
            KColorResult::Colorable(Vec::new())
        } else {
            KColorResult::BudgetExceeded
        };
    }
    if k == 1 {
        let has_edge = adj.iter().any(|nbrs| !nbrs.is_empty());
        return if has_edge {
            KColorResult::Uncolorable { visits: 1 }
        } else {
            KColorResult::Colorable(vec![0; n])
        };
    }

    let (core_verts, peel_order, core_adj) = peel_k_core(adj, k);
    match solve_core_k_color(&core_adj, k, max_visits, budget) {
        KColorResult::Uncolorable { visits } => KColorResult::Uncolorable { visits },
        KColorResult::BudgetExceeded => KColorResult::BudgetExceeded,
        KColorResult::Colorable(core_col) => {
            let mut full = vec![usize::MAX; n];
            for (ci, &v) in core_verts.iter().enumerate() {
                full[v] = core_col[ci];
            }
            for &v in peel_order.iter().rev() {
                let mut mask = 0u64;
                for &u in &adj[v] {
                    if full[u] < 64 {
                        mask |= 1u64 << full[u];
                    }
                }
                let c = mask.trailing_ones() as usize;
                full[v] = c;
            }
            KColorResult::Colorable(full)
        }
    }
}

fn induced_adj(block_adj: &[Vec<usize>], active: &[bool]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let active_ids: Vec<usize> = (0..block_adj.len()).filter(|&v| active[v]).collect();
    let mut map = vec![usize::MAX; block_adj.len()];
    for (ni, &old) in active_ids.iter().enumerate() {
        map[old] = ni;
    }
    let mut sub_adj = vec![Vec::new(); active_ids.len()];
    for (ni, &old) in active_ids.iter().enumerate() {
        for &u in &block_adj[old] {
            if map[u] != usize::MAX {
                sub_adj[ni].push(map[u]);
            }
        }
    }
    (active_ids, sub_adj)
}

/// Greedily shrinks a proven non-`k`-colorable block by single-vertex deletion into a compact obstruction.
#[must_use]
pub fn shrink_obstruction(
    block: &Block,
    k: usize,
    per_delete_visits: usize,
    budget: Budget,
) -> ObstructionSubgraph {
    let n = block.verts.len();
    let mut active = vec![true; n];
    if n <= 48 && n > k + 1 {
        let mut changed = true;
        while changed && !budget.is_stopped() {
            changed = false;
            let mut order: Vec<usize> = (0..n).filter(|&v| active[v]).collect();
            order.sort_unstable_by_key(|&v| {
                let d = block.local_adj[v].iter().filter(|&&u| active[u]).count();
                (d, v)
            });
            for v in order {
                if budget.is_stopped() {
                    break;
                }
                active[v] = false;
                let (_, sub_adj) = induced_adj(&block.local_adj, &active);
                if matches!(
                    check_k_colorable(&sub_adj, k, per_delete_visits, budget),
                    KColorResult::Uncolorable { .. }
                ) {
                    changed = true;
                } else {
                    active[v] = true;
                }
            }
        }
    }
    let (active_ids, sub_adj) = induced_adj(&block.local_adj, &active);
    let orig_verts: Vec<usize> = active_ids.iter().map(|&li| block.verts[li]).collect();
    let mut local_edges = Vec::new();
    for (u, nbrs) in sub_adj.iter().enumerate() {
        for &v in nbrs {
            if u < v {
                local_edges.push((u, v));
            }
        }
    }
    ObstructionSubgraph {
        orig_verts,
        local_edges,
    }
}
